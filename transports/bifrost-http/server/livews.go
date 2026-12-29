package server

import (
	"math"
	"strings"
	"sync"
	"time"

	bifrost "github.com/maximhq/bifrost/core"
	"github.com/maximhq/bifrost/core/schemas"
)

const (
	liveWSPluginName                      = "livews"
	liveWSSlotKey    schemas.BifrostContextKey = "kanga-live-ws-slot"

	liveWSWindow        = 1500 * time.Millisecond
	liveWSEmitInterval  = 250 * time.Millisecond
	liveWSMinSpanSec    = 0.25
	liveWSCharsPerToken = 4.0
)

// liveWSEventBroadcaster matches WebSocketHandler.BroadcastEvent so the plugin
// can be tested without spinning up a full HTTP/WebSocket server.
type liveWSEventBroadcaster interface {
	BroadcastEvent(eventType string, data interface{})
}

// liveWSLogEvent is the metadata-only payload emitted on /ws when an LLM
// request enters, streams progress, or exits Bifrost. Prompt and response
// bodies are never included.
type liveWSLogEvent struct {
	ID               string  `json:"id"`
	Timestamp        string  `json:"timestamp"`
	Status           string  `json:"status"`
	Phase            string  `json:"phase,omitempty"`
	Provider         string  `json:"provider,omitempty"`
	Model            string  `json:"model,omitempty"`
	RoutingRuleName  string  `json:"routing_rule_name,omitempty"`
	VirtualKeyName   string  `json:"virtual_key_name,omitempty"`
	FallbackIndex    int     `json:"fallback_index"`
	UserAgent        string  `json:"user_agent,omitempty"`
	ClientIP         string  `json:"client_ip,omitempty"`
	App              string  `json:"app,omitempty"`
	UserName         string  `json:"user_name,omitempty"`
	UserEmail        string  `json:"user_email,omitempty"`
	Stream           bool    `json:"stream"`
	EstDecodeTPS     float64 `json:"est_decode_tps,omitempty"`
	CompletionTokens int     `json:"completion_tokens,omitempty"`
	DecodeTPS        float64 `json:"decode_tps,omitempty"`
}

type liveWSDeltaSample struct {
	at    time.Time
	chars int
}

type liveWSSlot struct {
	mu              sync.Mutex
	activeID        string
	provider        string
	model           string
	routingRuleName string
	virtualKeyName  string
	fallbackIndex   int
	userAgent       string
	clientIP        string
	owuiUserName    string
	owuiUserEmail   string
	stream          bool
	startedAt       time.Time
	firstDeltaAt    time.Time
	lastEmitAt      time.Time
	samples         []liveWSDeltaSample
}

// liveWSPlugin broadcasts sub-second metadata-only request start, cloud stream
// progress (~tok/s), and end events over Bifrost's /ws endpoint after
// governance and routing have resolved the target.
type liveWSPlugin struct {
	broadcaster liveWSEventBroadcaster
	nowFn       func() time.Time
}

var (
	_ schemas.LLMPlugin           = (*liveWSPlugin)(nil)
	_ schemas.HTTPTransportPlugin = (*liveWSPlugin)(nil)
)

func newLiveWSPlugin(broadcaster liveWSEventBroadcaster) *liveWSPlugin {
	return &liveWSPlugin{
		broadcaster: broadcaster,
		nowFn:       time.Now,
	}
}

func (p *liveWSPlugin) now() time.Time {
	if p.nowFn != nil {
		return p.nowFn()
	}
	return time.Now()
}

func (*liveWSPlugin) GetName() string { return liveWSPluginName }
func (*liveWSPlugin) Cleanup() error  { return nil }

func (*liveWSPlugin) HTTPTransportPreAuthHook(_ *schemas.BifrostContext, _ *schemas.HTTPRequest) (*schemas.HTTPResponse, error) {
	return nil, nil
}

func (*liveWSPlugin) HTTPTransportPreHook(ctx *schemas.BifrostContext, req *schemas.HTTPRequest) (*schemas.HTTPResponse, error) {
	if ctx == nil {
		return nil, nil
	}
	slot := &liveWSSlot{}
	if req != nil {
		slot.userAgent = strings.TrimSpace(req.CaseInsensitiveHeaderLookup("user-agent"))
		slot.owuiUserName = strings.TrimSpace(req.CaseInsensitiveHeaderLookup("x-openwebui-user-name"))
		slot.owuiUserEmail = strings.TrimSpace(req.CaseInsensitiveHeaderLookup("x-openwebui-user-email"))
	}
	ctx.SetValue(liveWSSlotKey, slot)
	return nil, nil
}

func (p *liveWSPlugin) HTTPTransportPostHook(ctx *schemas.BifrostContext, _ *schemas.HTTPRequest, _ *schemas.HTTPResponse) error {
	if ctx == nil || p.broadcaster == nil {
		return nil
	}
	slot, ok := ctx.Value(liveWSSlotKey).(*liveWSSlot)
	if !ok || slot == nil {
		return nil
	}
	slot.mu.Lock()
	activeID := slot.activeID
	if activeID == "" {
		slot.mu.Unlock()
		return nil
	}
	ev := liveWSLogEvent{
		ID:              activeID,
		Timestamp:       p.now().UTC().Format(time.RFC3339Nano),
		Status:          "cancelled",
		Provider:        slot.provider,
		Model:           slot.model,
		RoutingRuleName: slot.routingRuleName,
		VirtualKeyName:  slot.virtualKeyName,
		FallbackIndex:   slot.fallbackIndex,
		UserAgent:       slot.userAgent,
		ClientIP:        slot.clientIP,
		App:             schemas.DetectAppFromUserAgent(slot.userAgent),
		UserName:        slot.owuiUserName,
		UserEmail:       slot.owuiUserEmail,
		Stream:          slot.stream,
	}
	slot.activeID = ""
	slot.samples = nil
	slot.mu.Unlock()
	p.broadcaster.BroadcastEvent("log", ev)
	return nil
}

func (*liveWSPlugin) HTTPTransportResponseHeadersHook(_ *schemas.BifrostContext, _ *schemas.HTTPRequest, _ *schemas.HTTPResponseMetadata) error {
	return nil
}

func (*liveWSPlugin) HTTPTransportStreamChunkHook(_ *schemas.BifrostContext, _ *schemas.HTTPRequest, chunk *schemas.BifrostStreamChunk) (*schemas.BifrostStreamChunk, error) {
	return chunk, nil
}

func (*liveWSPlugin) PreRequestHook(_ *schemas.BifrostContext, _ *schemas.BifrostRequest) error {
	return nil
}

func (p *liveWSPlugin) PreLLMHook(ctx *schemas.BifrostContext, req *schemas.BifrostRequest) (*schemas.BifrostRequest, *schemas.LLMPluginShortCircuit, error) {
	if ctx == nil || req == nil || p.broadcaster == nil {
		return req, nil, nil
	}
	if req.RequestType == schemas.ListModelsRequest {
		return req, nil, nil
	}
	reqID := bifrost.GetStringFromContext(ctx, schemas.BifrostContextKeyRequestID)
	if reqID == "" {
		return req, nil, nil
	}

	provider, model, _ := req.GetRequestFields()
	vkName := bifrost.GetStringFromContext(ctx, schemas.BifrostContextKeyGovernanceVirtualKeyName)
	ruleName := bifrost.GetStringFromContext(ctx, schemas.BifrostContextKeyGovernanceRoutingRuleName)
	fallbackIdx := bifrost.GetIntFromContext(ctx, schemas.BifrostContextKeyFallbackIndex)
	userAgent := bifrost.GetStringFromContext(ctx, schemas.BifrostContextKeyUserAgent)
	clientIP := bifrost.GetStringFromContext(ctx, schemas.BifrostContextKeyClientIP)
	userName := bifrost.GetStringFromContext(ctx, schemas.BifrostContextKeyUserName)
	userEmail := bifrost.GetStringFromContext(ctx, schemas.BifrostContextKeyUserEmail)
	stream := bifrost.IsStreamRequestType(req.RequestType)

	if headers, ok := ctx.Value(schemas.BifrostContextKeyRequestHeaders).(map[string]string); ok {
		if userName == "" {
			userName = strings.TrimSpace(headers["x-openwebui-user-name"])
		}
		if userEmail == "" {
			userEmail = strings.TrimSpace(headers["x-openwebui-user-email"])
		}
	}

	now := p.now()
	slot, _ := ctx.Value(liveWSSlotKey).(*liveWSSlot)
	if slot == nil {
		slot = &liveWSSlot{}
		ctx.SetValue(liveWSSlotKey, slot)
	}
	slot.mu.Lock()
	if userAgent == "" {
		userAgent = slot.userAgent
	}
	if userName == "" {
		userName = slot.owuiUserName
	}
	if userEmail == "" {
		userEmail = slot.owuiUserEmail
	}
	slot.activeID = reqID
	slot.provider = string(provider)
	slot.model = model
	slot.routingRuleName = ruleName
	slot.virtualKeyName = vkName
	slot.fallbackIndex = fallbackIdx
	slot.userAgent = userAgent
	slot.clientIP = clientIP
	slot.owuiUserName = userName
	slot.owuiUserEmail = userEmail
	slot.stream = stream
	slot.startedAt = now
	slot.firstDeltaAt = time.Time{}
	slot.lastEmitAt = time.Time{}
	slot.samples = nil
	slot.mu.Unlock()

	p.broadcaster.BroadcastEvent("log", liveWSLogEvent{
		ID:              reqID,
		Timestamp:       now.UTC().Format(time.RFC3339Nano),
		Status:          "processing",
		Phase:           "thinking",
		Provider:        string(provider),
		Model:           model,
		RoutingRuleName: ruleName,
		VirtualKeyName:  vkName,
		FallbackIndex:   fallbackIdx,
		UserAgent:       userAgent,
		ClientIP:        clientIP,
		App:             schemas.DetectAppFromUserAgent(userAgent),
		UserName:        userName,
		UserEmail:       userEmail,
		Stream:          stream,
	})
	return req, nil, nil
}

func (p *liveWSPlugin) PostLLMHook(ctx *schemas.BifrostContext, resp *schemas.BifrostResponse, bifrostErr *schemas.BifrostError) (*schemas.BifrostResponse, *schemas.BifrostError, error) {
	if ctx == nil || p.broadcaster == nil {
		return resp, bifrostErr, nil
	}
	requestType, provider, originalModel, resolvedModel := bifrost.GetResponseFields(resp, bifrostErr)
	if requestType == schemas.ListModelsRequest {
		return resp, bifrostErr, nil
	}

	slot, _ := ctx.Value(liveWSSlotKey).(*liveWSSlot)
	if slot == nil {
		return resp, bifrostErr, nil
	}

	now := p.now()
	isIntermediate := bifrost.IsStreamRequestType(requestType) && !bifrost.IsFinalChunk(ctx) && bifrostErr == nil
	if isIntermediate {
		chars := streamedDeltaChars(resp)
		if chars <= 0 {
			return resp, bifrostErr, nil
		}
		slot.mu.Lock()
		if slot.activeID == "" || strings.EqualFold(slot.provider, "bessie") {
			slot.mu.Unlock()
			return resp, bifrostErr, nil
		}
		isFirst := slot.firstDeltaAt.IsZero()
		if isFirst {
			slot.firstDeltaAt = now
		}
		slot.samples = append(slot.samples, liveWSDeltaSample{at: now, chars: chars})
		cutoff := now.Add(-liveWSWindow)
		trim := 0
		for trim < len(slot.samples) && slot.samples[trim].at.Before(cutoff) {
			trim++
		}
		if trim > 0 {
			slot.samples = slot.samples[trim:]
		}
		shouldEmit := isFirst || now.Sub(slot.lastEmitAt) >= liveWSEmitInterval
		if !shouldEmit {
			slot.mu.Unlock()
			return resp, bifrostErr, nil
		}
		windowChars := 0
		for _, s := range slot.samples {
			windowChars += s.chars
		}
		spanSec := now.Sub(slot.firstDeltaAt).Seconds()
		if spanSec > liveWSWindow.Seconds() {
			spanSec = liveWSWindow.Seconds()
		}
		if spanSec < liveWSMinSpanSec {
			spanSec = liveWSMinSpanSec
		}
		estTPS := math.Round((float64(windowChars)/liveWSCharsPerToken/spanSec)*10) / 10
		slot.lastEmitAt = now
		ev := liveWSLogEvent{
			ID:              slot.activeID,
			Timestamp:       now.UTC().Format(time.RFC3339Nano),
			Status:          "processing",
			Phase:           "streaming",
			Provider:        slot.provider,
			Model:           slot.model,
			RoutingRuleName: slot.routingRuleName,
			VirtualKeyName:  slot.virtualKeyName,
			FallbackIndex:   slot.fallbackIndex,
			UserAgent:       slot.userAgent,
			ClientIP:        slot.clientIP,
			App:             schemas.DetectAppFromUserAgent(slot.userAgent),
			UserName:        slot.owuiUserName,
			UserEmail:       slot.owuiUserEmail,
			Stream:          slot.stream,
			EstDecodeTPS:    estTPS,
		}
		slot.mu.Unlock()
		p.broadcaster.BroadcastEvent("log", ev)
		return resp, bifrostErr, nil
	}

	slot.mu.Lock()
	activeID := slot.activeID
	if activeID == "" {
		slot.mu.Unlock()
		return resp, bifrostErr, nil
	}
	evProvider := string(provider)
	if evProvider == "" {
		evProvider = slot.provider
	}
	evModel := resolvedModel
	if evModel == "" {
		evModel = originalModel
	}
	if evModel == "" {
		evModel = slot.model
	}
	status := "success"
	if bifrostErr != nil {
		status = "error"
	}
	completionTokens := finalCompletionTokens(resp)
	decodeTPS := 0.0
	if completionTokens > 0 {
		base := slot.firstDeltaAt
		if base.IsZero() {
			base = slot.startedAt
		}
		if !base.IsZero() {
			durSec := now.Sub(base).Seconds()
			if durSec < 0.05 {
				durSec = 0.05
			}
			decodeTPS = math.Round((float64(completionTokens)/durSec)*10) / 10
		}
	}
	ev := liveWSLogEvent{
		ID:               activeID,
		Timestamp:        now.UTC().Format(time.RFC3339Nano),
		Status:           status,
		Provider:         evProvider,
		Model:            evModel,
		RoutingRuleName:  slot.routingRuleName,
		VirtualKeyName:   slot.virtualKeyName,
		FallbackIndex:    slot.fallbackIndex,
		UserAgent:        slot.userAgent,
		ClientIP:         slot.clientIP,
		App:              schemas.DetectAppFromUserAgent(slot.userAgent),
		UserName:         slot.owuiUserName,
		UserEmail:        slot.owuiUserEmail,
		Stream:           slot.stream,
		CompletionTokens: completionTokens,
		DecodeTPS:        decodeTPS,
	}
	slot.activeID = ""
	slot.samples = nil
	slot.mu.Unlock()

	p.broadcaster.BroadcastEvent("log", ev)
	return resp, bifrostErr, nil
}

// streamedDeltaChars counts streamed output characters across normalized Chat
// Completions and Responses API delta frames without retaining any text.
func streamedDeltaChars(resp *schemas.BifrostResponse) int {
	if resp == nil {
		return 0
	}
	total := 0
	if resp.ChatResponse != nil {
		for _, ch := range resp.ChatResponse.Choices {
			if ch.ChatStreamResponseChoice == nil || ch.ChatStreamResponseChoice.Delta == nil {
				continue
			}
			d := ch.ChatStreamResponseChoice.Delta
			if d.Content != nil {
				total += len(*d.Content)
			}
			if d.Reasoning != nil {
				total += len(*d.Reasoning)
			}
			for _, rd := range d.ReasoningDetails {
				if rd.Text != nil {
					total += len(*rd.Text)
				}
				if rd.Summary != nil {
					total += len(*rd.Summary)
				}
			}
			for _, tc := range d.ToolCalls {
				total += len(tc.Function.Arguments)
			}
		}
	}
	if resp.ResponsesStreamResponse != nil {
		r := resp.ResponsesStreamResponse
		if strings.HasSuffix(string(r.Type), ".delta") && r.Delta != nil {
			total += len(*r.Delta)
		}
	}
	if resp.TextCompletionResponse != nil {
		for _, ch := range resp.TextCompletionResponse.Choices {
			if ch.TextCompletionResponseChoice != nil && ch.TextCompletionResponseChoice.Text != nil {
				total += len(*ch.TextCompletionResponseChoice.Text)
			}
		}
	}
	return total
}

// finalCompletionTokens extracts provider-reported output tokens on terminal frames.
func finalCompletionTokens(resp *schemas.BifrostResponse) int {
	if resp == nil {
		return 0
	}
	if resp.ChatResponse != nil && resp.ChatResponse.Usage != nil {
		return resp.ChatResponse.Usage.CompletionTokens
	}
	if resp.ResponsesStreamResponse != nil && resp.ResponsesStreamResponse.Response != nil && resp.ResponsesStreamResponse.Response.Usage != nil {
		return resp.ResponsesStreamResponse.Response.Usage.OutputTokens
	}
	if resp.ResponsesResponse != nil && resp.ResponsesResponse.Usage != nil {
		return resp.ResponsesResponse.Usage.OutputTokens
	}
	if resp.TextCompletionResponse != nil && resp.TextCompletionResponse.Usage != nil {
		return resp.TextCompletionResponse.Usage.CompletionTokens
	}
	return 0
}
