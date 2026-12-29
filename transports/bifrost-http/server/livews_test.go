package server

import (
	"context"
	"sync"
	"testing"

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
	require.Equal(t, "bessie", events[0].data.Provider)
	require.Equal(t, "DeepSeek-V4.1-Flash-1214", events[0].data.Model)
	require.Equal(t, "auto", events[0].data.RoutingRuleName)
	require.Equal(t, "gateway", events[0].data.VirtualKeyName)
	require.Equal(t, "Adrian Cantrill", events[0].data.UserName)
	require.Equal(t, "adrian@kangaranch.net", events[0].data.UserEmail)
	require.Equal(t, "Python/3.12 aiohttp/3.14.5", events[0].data.UserAgent)
	require.True(t, events[0].data.Stream)

	// Intermediate stream chunk must not emit a duplicate WS event.
	chunkResp := &schemas.BifrostResponse{
		ChatResponse: &schemas.BifrostChatResponse{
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
