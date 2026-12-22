package tuner

import (
	"context"
	"errors"
	"fmt"
	"strings"

	"github.com/coltonBelfils/lightrail/internal/llama"
)

// Format is a model's chat format: the trusted delimiters LightRail puts
// around messages, since every prompt is a token array LightRail renders
// itself (§5.1). Onboarding picks it from the GGUF (DetectFormat).
type Format struct {
	Name string // "chatml", "harmony" or "glm"
	// System opens the conversation with its system message.
	System func(system string) string
	// UserStart opens a user message. UserEnd closes it and opens the
	// assistant's, stopping before any thinking start tag (§4.4).
	UserStart, UserEnd string
	// Close closes an assistant message after its stripped EOG token; ""
	// when the next message's opening closes it.
	Close string
	// NoticeOpen and NoticeClose frame a rewind notice after a pre-turn
	// prompt: they close the open assistant message, add the notice and
	// open a fresh assistant turn (§4.4, truncation).
	NoticeOpen, NoticeClose string
	// EOG are the texts of the model's end-of-generation tokens.
	EOG []string
	// Sampling is how LightRail samples the format's models (§4.2), without
	// a seed. Unset, llama-server's own defaults would apply (LTRL-273).
	Sampling map[string]any
}

// ChatML is Qwen3-Coder's format.
var ChatML = Format{
	Name:        "chatml",
	System:      func(s string) string { return "<|im_start|>system\n" + s + "<|im_end|>\n" },
	UserStart:   "<|im_start|>user\n",
	UserEnd:     "<|im_end|>\n<|im_start|>assistant\n",
	Close:       "<|im_end|>\n",
	NoticeClose: "<|im_end|>\n<|im_start|>assistant\n",
	EOG:         []string{"<|im_end|>", "<|endoftext|>"},
	// Qwen's recommendation for Qwen3-Coder.
	Sampling: map[string]any{"temperature": 0.7, "top_p": 0.8, "top_k": 20, "repeat_penalty": 1.05},
}

// HarmonyChat is gpt-oss's format, at low reasoning effort (Question 3b).
var HarmonyChat = Format{
	Name: "harmony",
	System: func(s string) string {
		return "<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\n\nReasoning: low\n\n" +
			"# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|>" +
			"<|start|>developer<|message|># Instructions\n\n" + s + "<|end|>"
	},
	UserStart:   "<|start|>user<|message|>",
	UserEnd:     "<|end|><|start|>assistant",
	Close:       "<|end|>",
	NoticeOpen:  "<|channel|>commentary<|message|>",
	NoticeClose: "<|end|><|start|>assistant",
	EOG:         []string{"<|return|>", "<|call|>"},
	// The user's gpt-oss-coder settings.
	Sampling: map[string]any{"temperature": 0.2, "top_p": 0.95, "top_k": 40, "repeat_penalty": 1.1, "repeat_last_n": 128},
}

// GLMChat is GLM-4.7-Flash's format. Its template ends the prompt with
// <think>; LightRail stops before it (§4.4). A message is closed by the
// next one's opening, so a rewind notice is a user message.
var GLMChat = Format{
	Name:        "glm",
	System:      func(s string) string { return "[gMASK]<sop><|system|>" + s },
	UserStart:   "<|user|>",
	UserEnd:     "<|assistant|>",
	NoticeOpen:  "<|user|>",
	NoticeClose: "<|assistant|>",
	EOG:         []string{"<|user|>", "<|observation|>", "<|endoftext|>"},
	// As in Layer 0 Question 3b.
	Sampling: map[string]any{"temperature": 0.7, "top_p": 1.0},
}

// ErrUnsupportedFormat means LightRail has no renderer for the model's
// chat format, so onboarding refuses it.
var ErrUnsupportedFormat = errors.New("unsupported chat format")

// DetectFormat picks the chat format from the GGUF, and whether the
// template has a <think> block (gpt-oss always reasons, in Harmony's
// analysis channel). The gpt-oss file has no template (Layer 0), so it is
// known by its architecture.
func DetectFormat(m *Model) (f Format, thinks bool, err error) {
	tmpl := m.ChatTemplate()
	switch {
	case m.Architecture() == "gpt-oss":
		return HarmonyChat, true, nil
	case strings.HasPrefix(tmpl, "[gMASK]") && strings.Contains(tmpl, "<|assistant|>"):
		return GLMChat, strings.Contains(tmpl, "<think>"), nil
	case strings.Contains(tmpl, "<|im_start|>"):
		return ChatML, strings.Contains(tmpl, "<think>"), nil
	}
	return Format{}, false, fmt.Errorf("%w: architecture %q, %d-byte template", ErrUnsupportedFormat, m.Architecture(), len(tmpl))
}

// Prompt renders a conversation opening: the system message, then one user
// message and the assistant's start.
func (f Format) Prompt(system, user string) string {
	return f.System(system) + f.UserStart + user + f.UserEnd
}

// SetEOG marks the format's end-of-generation tokens in c, so that a
// trailing one is stripped from results (the arena owns the delimiter).
func (f Format) SetEOG(ctx context.Context, c *llama.Client) error {
	for _, tag := range f.EOG {
		ids, err := c.TokenizeTrusted(ctx, tag)
		if err != nil {
			return err
		}
		if len(ids) == 1 {
			c.EOG[ids[0]] = true
		}
	}
	return nil
}
