package server

import (
	"context"
	"sync"
	"testing"
	"time"

	"github.com/maximhq/bifrost/core/schemas"
	"github.com/stretchr/testify/require"
)

type recordingBroadcaster struct {
	mu     sync.Mutex
	events []recordedWSEvent
}

type recordedWSEvent struct {
	eventType string
	data      liveWSLogEvent
}

func (r *recordingBroadcaster) BroadcastEvent(eventType string, data interface{}) {
	r.mu.Lock()
	defer r.mu.Unlock()
	ev, ok := data.(liveWSLogEvent)
	if !ok {
		return
	}
	r.events = append(r.events, recordedWSEvent{eventType: eventType, data: ev})
}

func (r *recordingBroadcaster) snapshot() []recordedWSEvent {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make([]recordedWSEvent, len(r.events))
	copy(out, r.events)
	return out
}

func TestLiveWSPluginStreamingLifecycleAndOpenWebUIHeaders(t *testing.T) {
	bc := &recordingBroadcaster{}
	p := newLiveWSPlugin(bc)

	ctx := schemas.NewBifrostContext(context.Background(), schemas.NoDeadline)
	ctx.SetValue(schemas.BifrostContextKeyRequestID, "req-stream-1")
	ctx.SetValue(schemas.BifrostContextKeyGovernanceVirtualKeyName, "gateway")
	ctx.SetValue(schemas.BifrostContextKeyGovernanceRoutingRuleName, "auto")
	ctx.SetValue(schemas.BifrostContextKeyClientIP, "10.43.12.11")

	_, err := p.HTTPTransportPreHook(ctx, &schemas.HTTPRequest{
		Headers: map[string]string{
			"User-Agent":             "Python/3.12 aiohttp/3.14.5",
			"X-OpenWebUI-User-Name":  "Adrian Cantrill",
			"X-OpenWebUI-User-Email": "adrian@kangaranch.net",
		},
	})
	require.NoError(t, err)

	req := &schemas.BifrostRequest{
		RequestType: schemas.ChatCompletionStreamRequest,
		ChatRequest: &schemas.BifrostChatRequest{
			Provider: schemas.ModelProvider("bessie"),
			Model:    "DeepSeek-V4.1-Flash-1214",
		},
	}
	_, _, err = p.PreLLMHook(ctx, req)
	require.NoError(t, err)

	events := bc.snapshot()
	require.Len(t, events, 1)
	require.Equal(t, "log", events[0].eventType)
	require.Equal(t, "processing", events[0].data.Status)
	require.Equal(t, "thinking", events[0].data.Phase)
	require.Equal(t, "bessie", events[0].data.Provider)
	require.Equal(t, "DeepSeek-V4.1-Flash-1214", events[0].data.Model)
	require.Equal(t, "auto", events[0].data.RoutingRuleName)
	require.Equal(t, "gateway", events[0].data.VirtualKeyName)
	require.Equal(t, "Adrian Cantrill", events[0].data.UserName)
	require.Equal(t, "adrian@kangaranch.net", events[0].data.UserEmail)
	require.Equal(t, "Python/3.12 aiohttp/3.14.5", events[0].data.UserAgent)
	require.True(t, events[0].data.Stream)

	// Intermediate stream chunk for bessie must not emit extra WS progress frames.
	text := "hello world"
	chunkResp := &schemas.BifrostResponse{
		ChatResponse: &schemas.BifrostChatResponse{
			Choices: []schemas.BifrostResponseChoice{
				{ChatStreamResponseChoice: &schemas.ChatStreamResponseChoice{Delta: &schemas.ChatStreamResponseChoiceDelta{Content: &text}}},
			},
			ExtraFields: schemas.BifrostResponseExtraFields{
				RequestType:            schemas.ChatCompletionStreamRequest,
				Provider:               schemas.ModelProvider("bessie"),
				OriginalModelRequested: "DeepSeek-V4.1-Flash-1214",
			},
		},
	}
	ctx.SetValue(schemas.BifrostContextKeyStreamEndIndicator, false)
	_, _, err = p.PostLLMHook(ctx, chunkResp, nil)
	require.NoError(t, err)
	require.Len(t, bc.snapshot(), 1)

	// Final stream chunk emits terminal success event.
	ctx.SetValue(schemas.BifrostContextKeyStreamEndIndicator, true)
	_, _, err = p.PostLLMHook(ctx, chunkResp, nil)
	require.NoError(t, err)

	events = bc.snapshot()
	require.Len(t, events, 2)
	require.Equal(t, "success", events[1].data.Status)
	require.Equal(t, "req-stream-1", events[1].data.ID)

	// Post transport safety net is a no-op once PostLLMHook already closed the slot.
	require.NoError(t, p.HTTPTransportPostHook(ctx, nil, nil))
	require.Len(t, bc.snapshot(), 2)
}

func TestLiveWSPluginCloudStreamingEstimatedTPS(t *testing.T) {
	bc := &recordingBroadcaster{}
	p := newLiveWSPlugin(bc)
	now := time.Date(2026, 12, 29, 6, 0, 0, 0, time.UTC)
	p.nowFn = func() time.Time { return now }

	ctx := schemas.NewBifrostContext(context.Background(), schemas.NoDeadline)
	ctx.SetValue(schemas.BifrostContextKeyRequestID, "req-cloud-1")
	ctx.SetValue(schemas.BifrostContextKeyUserAgent, "omp/19.8.15")

	_, err := p.HTTPTransportPreHook(ctx, &schemas.HTTPRequest{})
	require.NoError(t, err)

	req := &schemas.BifrostRequest{
		RequestType: schemas.ChatCompletionStreamRequest,
		ChatRequest: &schemas.BifrostChatRequest{
			Provider: schemas.ModelProvider("anthropic"),
			Model:    "claude-sonnet-4-6",
		},
	}
	_, _, err = p.PreLLMHook(ctx, req)
	require.NoError(t, err)
	require.Equal(t, "thinking", bc.snapshot()[0].data.Phase)

	mkChunk := func(s string) *schemas.BifrostResponse {
		return &schemas.BifrostResponse{
			ChatResponse: &schemas.BifrostChatResponse{
				Choices: []schemas.BifrostResponseChoice{
					{ChatStreamResponseChoice: &schemas.ChatStreamResponseChoice{Delta: &schemas.ChatStreamResponseChoiceDelta{Content: &s}}},
				},
				ExtraFields: schemas.BifrostResponseExtraFields{
					RequestType:            schemas.ChatCompletionStreamRequest,
					Provider:               schemas.ModelProvider("anthropic"),
					OriginalModelRequested: "claude-sonnet-4-6",
				},
			},
		}
	}

	// First delta arrives at +300ms: emits immediately as phase="streaming".
	now = now.Add(300 * time.Millisecond)
	ctx.SetValue(schemas.BifrostContextKeyStreamEndIndicator, false)
	_, _, err = p.PostLLMHook(ctx, mkChunk("12345678901234567890"), nil) // 20 chars = 5 est tokens
	require.NoError(t, err)
	events := bc.snapshot()
	require.Len(t, events, 2)
	require.Equal(t, "streaming", events[1].data.Phase)
	require.Equal(t, 20.0, events[1].data.EstDecodeTPS) // 5 tok / 0.25s clamp

	// Chunk at +400ms (100ms after emit): throttled, no extra WS frame yet.
	now = now.Add(100 * time.Millisecond)
	_, _, err = p.PostLLMHook(ctx, mkChunk("1234567890123456789012345678901234567890"), nil) // 40 chars = 10 est tokens
	require.NoError(t, err)
	require.Len(t, bc.snapshot(), 2)

	// Chunk at +800ms (500ms after first delta): emits updated sliding rate.
	now = now.Add(400 * time.Millisecond)
	_, _, err = p.PostLLMHook(ctx, mkChunk("1234567890123456789012345678901234567890"), nil) // 40 chars = 10 est tokens
	require.NoError(t, err)
	events = bc.snapshot()
	require.Len(t, events, 3)
	// Total 100 chars = 25 est tokens over 0.5s = 50.0 tok/s
	require.Equal(t, 50.0, events[2].data.EstDecodeTPS)

	// Final chunk at +1300ms (1.0s since first delta) with exact completion_tokens=60.
	now = now.Add(500 * time.Millisecond)
	ctx.SetValue(schemas.BifrostContextKeyStreamEndIndicator, true)
	finalResp := &schemas.BifrostResponse{
		ChatResponse: &schemas.BifrostChatResponse{
			Usage: &schemas.BifrostLLMUsage{CompletionTokens: 60},
			ExtraFields: schemas.BifrostResponseExtraFields{
				RequestType:            schemas.ChatCompletionStreamRequest,
				Provider:               schemas.ModelProvider("anthropic"),
				OriginalModelRequested: "claude-sonnet-4-6",
			},
		},
	}
	_, _, err = p.PostLLMHook(ctx, finalResp, nil)
	require.NoError(t, err)
	events = bc.snapshot()
	require.Len(t, events, 4)
	require.Equal(t, "success", events[3].data.Status)
	require.Equal(t, 60, events[3].data.CompletionTokens)
	require.Equal(t, 60.0, events[3].data.DecodeTPS)
}

func TestLiveWSPluginResponsesStreamDeltaCounting(t *testing.T) {
	delta := "0123456789abcdef" // 16 chars
	deltaResp := &schemas.BifrostResponse{
		ResponsesStreamResponse: &schemas.BifrostResponsesStreamResponse{
			Type:  schemas.ResponsesStreamResponseTypeOutputTextDelta,
			Delta: &delta,
		},
	}
	require.Equal(t, 16, streamedDeltaChars(deltaResp))

	// Done event must not be double-counted.
	doneResp := &schemas.BifrostResponse{
		ResponsesStreamResponse: &schemas.BifrostResponsesStreamResponse{
			Type: schemas.ResponsesStreamResponseTypeOutputTextDone,
			Text: &delta,
		},
	}
	require.Equal(t, 0, streamedDeltaChars(doneResp))
}

func TestLiveWSPluginCancelledMidStreamEmitsCancelled(t *testing.T) {
	bc := &recordingBroadcaster{}
	p := newLiveWSPlugin(bc)

	ctx := schemas.NewBifrostContext(context.Background(), schemas.NoDeadline)
	ctx.SetValue(schemas.BifrostContextKeyRequestID, "req-cancel-1")
	ctx.SetValue(schemas.BifrostContextKeyUserAgent, "omp/19.8.15")

	_, err := p.HTTPTransportPreHook(ctx, &schemas.HTTPRequest{})
	require.NoError(t, err)

	req := &schemas.BifrostRequest{
		RequestType: schemas.ChatCompletionStreamRequest,
		ChatRequest: &schemas.BifrostChatRequest{
			Provider: schemas.ModelProvider("bessie"),
			Model:    "DeepSeek-V4.1-Flash-1214",
		},
	}
	_, _, err = p.PreLLMHook(ctx, req)
	require.NoError(t, err)
	require.Len(t, bc.snapshot(), 1)

	// Client disconnects before final chunk; HTTPTransportPostHook clears slot.
	require.NoError(t, p.HTTPTransportPostHook(ctx, nil, nil))
	events := bc.snapshot()
	require.Len(t, events, 2)
	require.Equal(t, "cancelled", events[1].data.Status)
	require.Equal(t, "req-cancel-1", events[1].data.ID)
}

func TestLiveWSPluginIgnoresListModels(t *testing.T) {
	bc := &recordingBroadcaster{}
	p := newLiveWSPlugin(bc)

	ctx := schemas.NewBifrostContext(context.Background(), schemas.NoDeadline)
	ctx.SetValue(schemas.BifrostContextKeyRequestID, "req-list-1")

	_, _, err := p.PreLLMHook(ctx, &schemas.BifrostRequest{
		RequestType: schemas.ListModelsRequest,
	})
	require.NoError(t, err)
	require.Empty(t, bc.snapshot())
}
