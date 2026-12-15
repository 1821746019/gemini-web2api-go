package app

import (
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"hash"
	"io"
	"math"
	"net/http"
	"strconv"
	"strings"
	"unicode"
)

// Anthropic Messages API 适配层（POST /v1/messages 与 POST /v1/messages/count_tokens）。
//
// 仅做协议翻译：把 Anthropic 请求（system / messages / tools / tool_choice / image / document /
// tool_use / tool_result）转换成内部统一的 OpenAI messages/tools 结构，复用完整的
// callGeminiConv（服务端多轮续接、极简归档、工具闸门、额度感知调度与严格模型切换）与
// callGeminiCtx 主链路，再把响应（含 thinking / text / tool_use）按标准 Anthropic JSON
// 或 SSE 事件流（message_start -> content_block_* -> message_delta -> message_stop）返回。

type anthropicRequest struct {
	Model         string                 `json:"model"`
	MaxTokens     int                    `json:"max_tokens,omitempty"`
	System        json.RawMessage        `json:"system,omitempty"`
	Messages      []anthropicMessage     `json:"messages"`
	Tools         []anthropicTool        `json:"tools,omitempty"`
	ToolChoice    json.RawMessage        `json:"tool_choice,omitempty"`
	Stream        bool                   `json:"stream,omitempty"`
	Thinking      json.RawMessage        `json:"thinking,omitempty"`
	OutputConfig  json.RawMessage        `json:"output_config,omitempty"`
	Metadata      *anthropicMetadata     `json:"metadata,omitempty"`
	StopSequences []string               `json:"stop_sequences,omitempty"`
	Extra         map[string]interface{} `json:"-"`
}

type anthropicMetadata struct {
	UserID string `json:"user_id,omitempty"`
}

type anthropicMessage struct {
	Role    string          `json:"role"`
	Content json.RawMessage `json:"content"`
}

type anthropicContentBlock struct {
	Type      string                 `json:"type"`
	Text      string                 `json:"text,omitempty"`
	Thinking  string                 `json:"thinking,omitempty"`
	ID        string                 `json:"id,omitempty"`
	Name      string                 `json:"name,omitempty"`
	Input     json.RawMessage        `json:"input,omitempty"`
	ToolUseID string                 `json:"tool_use_id,omitempty"`
	Content   json.RawMessage        `json:"content,omitempty"`
	IsError   bool                   `json:"is_error,omitempty"`
	Source    *anthropicMediaSource  `json:"source,omitempty"`
	Title     string                 `json:"title,omitempty"`
	Extra     map[string]interface{} `json:"-"`
}

type anthropicMediaSource struct {
	Type      string `json:"type"`
	MediaType string `json:"media_type,omitempty"`
	Data      string `json:"data,omitempty"`
	URL       string `json:"url,omitempty"`
}

type anthropicTool struct {
	Type        string      `json:"type,omitempty"`
	Name        string      `json:"name"`
	Description string      `json:"description,omitempty"`
	InputSchema interface{} `json:"input_schema,omitempty"`
}

type anthropicToolChoice struct {
	Type string `json:"type"`
	Name string `json:"name,omitempty"`
}

// anthropicToOpenAI 把 Anthropic Messages 请求转换为内部统一 messages / tools / tool_choice。
func anthropicToOpenAI(req *anthropicRequest) ([]map[string]interface{}, []map[string]interface{}, interface{}, error) {
	var messages []map[string]interface{}
	if sys, err := anthropicSystemText(req.System); err != nil {
		return nil, nil, nil, err
	} else if sys != "" {
		messages = append(messages, map[string]interface{}{"role": "system", "content": sys})
	}

	toolIDToName := map[string]string{}
	for _, msg := range req.Messages {
		role := strings.ToLower(strings.TrimSpace(msg.Role))
		if role != "user" && role != "assistant" {
			return nil, nil, nil, fmt.Errorf("unsupported message role %q (expected user or assistant)", msg.Role)
		}
		blocks, err := parseAnthropicContentBlocks(msg.Content)
		if err != nil {
			return nil, nil, nil, fmt.Errorf("invalid %s message content: %w", role, err)
		}

		if role == "assistant" {
			var texts []string
			var calls []interface{}
			for _, b := range blocks {
				switch b.Type {
				case "text":
					if b.Text != "" {
						texts = append(texts, b.Text)
					}
				case "thinking", "redacted_thinking":
					// 历史思考链不重新喂给上游，与 OpenAI / Gemini 适配层保持一致。
				case "tool_use":
					if strings.TrimSpace(b.Name) == "" {
						return nil, nil, nil, fmt.Errorf("assistant tool_use block missing name")
					}
					id := strings.TrimSpace(b.ID)
					if id == "" {
						id = "toolu_" + randHex(12)
					}
					toolIDToName[id] = b.Name
					_, compactArgs := parseToolInputObject(string(b.Input))
					calls = append(calls, map[string]interface{}{
						"id":   id,
						"type": "function",
						"function": map[string]interface{}{
							"name":      b.Name,
							"arguments": compactArgs,
						},
					})
				}
			}
			text := strings.Join(texts, "\n")
			if text == "" && len(calls) == 0 {
				continue
			}
			m := map[string]interface{}{"role": "assistant", "content": text}
			if len(calls) > 0 {
				m["tool_calls"] = calls
			}
			messages = append(messages, m)
			continue
		}

		// role == "user": 可能混合多个 tool_result 与后续用户文本/媒体；
		// 按 Anthropic 语义先发射所有 tool 消息，再发射附带的用户文本/媒体，保证角色与时序保真。
		var texts []string
		var media []interface{}
		for _, b := range blocks {
			switch b.Type {
			case "text":
				if b.Text != "" {
					texts = append(texts, b.Text)
				}
			case "tool_result":
				resText, resMedia, err := anthropicToolResultContent(b.Content, b.IsError)
				if err != nil {
					return nil, nil, nil, err
				}
				toolMsg := map[string]interface{}{
					"role":         "tool",
					"tool_call_id": b.ToolUseID,
					"content":      resText,
				}
				if name := toolIDToName[b.ToolUseID]; name != "" {
					toolMsg["name"] = name
				}
				messages = append(messages, toolMsg)
				media = append(media, resMedia...)
			case "image":
				part, err := anthropicImagePart(b.Source)
				if err != nil {
					return nil, nil, nil, err
				}
				media = append(media, part)
			case "document":
				docText, docPart, err := anthropicDocumentPart(b.Source, b.Title, len(media)+1)
				if err != nil {
					return nil, nil, nil, err
				}
				if docText != "" {
					texts = append(texts, docText)
				}
				if docPart != nil {
					media = append(media, docPart)
				}
			}
		}
		text := strings.Join(texts, "\n")
		if len(media) > 0 {
			content := media
			if text != "" {
				content = append([]interface{}{map[string]interface{}{"type": "text", "text": text}}, media...)
			}
			messages = append(messages, map[string]interface{}{"role": "user", "content": content})
		} else if text != "" {
			messages = append(messages, map[string]interface{}{"role": "user", "content": text})
		}
	}

	var tools []map[string]interface{}
	for _, t := range req.Tools {
		name := strings.TrimSpace(t.Name)
		if name == "" {
			continue
		}
		schema := t.InputSchema
		if schema == nil {
			schema = map[string]interface{}{"type": "object", "properties": map[string]interface{}{}}
		}
		tools = append(tools, map[string]interface{}{
			"type": "function",
			"function": map[string]interface{}{
				"name":        name,
				"description": t.Description,
				"parameters":  schema,
			},
		})
	}

	toolChoice, err := anthropicToolChoiceToOpenAI(req.ToolChoice)
	if err != nil {
		return nil, nil, nil, err
	}
	return messages, tools, toolChoice, nil
}

func anthropicSystemText(raw json.RawMessage) (string, error) {
	trimmed := strings.TrimSpace(string(raw))
	if trimmed == "" || trimmed == "null" {
		return "", nil
	}
	var s string
	if json.Unmarshal(raw, &s) == nil {
		return s, nil
	}
	var blocks []anthropicContentBlock
	if err := json.Unmarshal(raw, &blocks); err != nil {
		return "", fmt.Errorf("invalid system field: %w", err)
	}
	var bits []string
	for _, b := range blocks {
		if b.Type == "" || b.Type == "text" {
			if b.Text != "" {
				bits = append(bits, b.Text)
			}
		}
	}
	return strings.Join(bits, "\n"), nil
}

func parseAnthropicContentBlocks(raw json.RawMessage) ([]anthropicContentBlock, error) {
	trimmed := strings.TrimSpace(string(raw))
	if trimmed == "" || trimmed == "null" {
		return nil, nil
	}
	var s string
	if json.Unmarshal(raw, &s) == nil {
		return []anthropicContentBlock{{Type: "text", Text: s}}, nil
	}
	var blocks []anthropicContentBlock
	if err := json.Unmarshal(raw, &blocks); err != nil {
		return nil, err
	}
	return blocks, nil
}

func applyToolErrorPrefix(s string, isError bool) string {
	if !isError {
		return s
	}
	if s == "" {
		return "tool execution failed"
	}
	if !hasErrorPrefix(s) {
		return "Error: " + s
	}
	return s
}

func anthropicToolResultContent(raw json.RawMessage, isError bool) (string, []interface{}, error) {
	trimmed := strings.TrimSpace(string(raw))
	if trimmed == "" || trimmed == "null" {
		return applyToolErrorPrefix("", isError), nil, nil
	}
	var s string
	if json.Unmarshal(raw, &s) == nil {
		return applyToolErrorPrefix(s, isError), nil, nil
	}
	var blocks []anthropicContentBlock
	if err := json.Unmarshal(raw, &blocks); err != nil {
		// 兼容极少数非数组 JSON 对象结果，原样序列化为文本并保留 is_error 语义。
		return applyToolErrorPrefix(trimmed, isError), nil, nil
	}
	var texts []string
	var media []interface{}
	for _, b := range blocks {
		switch b.Type {
		case "text":
			if b.Text != "" {
				texts = append(texts, b.Text)
			}
		case "image":
			part, err := anthropicImagePart(b.Source)
			if err != nil {
				return "", nil, err
			}
			media = append(media, part)
		case "document":
			docText, docPart, err := anthropicDocumentPart(b.Source, b.Title, len(media)+1)
			if err != nil {
				return "", nil, err
			}
			if docText != "" {
				texts = append(texts, docText)
			}
			if docPart != nil {
				media = append(media, docPart)
			}
		}
	}
	return applyToolErrorPrefix(strings.Join(texts, "\n"), isError), media, nil
}

func hasErrorPrefix(s string) bool {
	lower := strings.ToLower(strings.TrimSpace(s))
	return strings.HasPrefix(lower, "error") || strings.HasPrefix(lower, "❌") || strings.Contains(lower, "exit code")
}

func anthropicImagePart(src *anthropicMediaSource) (map[string]interface{}, error) {
	if src == nil {
		return nil, fmt.Errorf("image block missing source")
	}
	switch src.Type {
	case "base64":
		mt, err := normalizeFileMIME(src.MediaType)
		if err != nil {
			return nil, err
		}
		if !strings.HasPrefix(mt, "image/") {
			return nil, fmt.Errorf("image block requires image/* media_type, got %q", src.MediaType)
		}
		if strings.TrimSpace(src.Data) == "" {
			return nil, fmt.Errorf("image block missing base64 data")
		}
		return map[string]interface{}{
			"type":      "image_url",
			"image_url": map[string]interface{}{"url": "data:" + mt + ";base64," + src.Data},
		}, nil
	case "url":
		u := strings.TrimSpace(src.URL)
		if !strings.HasPrefix(u, "http://") && !strings.HasPrefix(u, "https://") {
			return nil, fmt.Errorf("image source url must be http(s): %q", u)
		}
		return map[string]interface{}{
			"type":      "image_url",
			"image_url": map[string]interface{}{"url": u},
		}, nil
	default:
		return nil, fmt.Errorf("unsupported image source type %q (expected base64 or url)", src.Type)
	}
}

func anthropicDocumentPart(src *anthropicMediaSource, title string, seq int) (string, map[string]interface{}, error) {
	if src == nil {
		return "", nil, fmt.Errorf("document block missing source")
	}
	switch src.Type {
	case "text":
		return src.Data, nil, nil
	case "base64":
		mt, err := normalizeFileMIME(src.MediaType)
		if err != nil {
			return "", nil, err
		}
		if strings.TrimSpace(src.Data) == "" {
			return "", nil, fmt.Errorf("document block missing base64 data")
		}
		dataURL := "data:" + mt + ";base64," + src.Data
		if strings.HasPrefix(mt, "image/") || strings.HasPrefix(mt, "video/") {
			part, err := mediaPart(mt, dataURL)
			return "", part, err
		}
		name := sanitizeDocumentFilename(title, mt, seq)
		return "", map[string]interface{}{"type": "input_file", "filename": name, "file_data": dataURL}, nil
	case "url":
		u := strings.TrimSpace(src.URL)
		if !strings.HasPrefix(u, "http://") && !strings.HasPrefix(u, "https://") {
			return "", nil, fmt.Errorf("document source url must be http(s): %q", u)
		}
		normMT := strings.ToLower(strings.TrimSpace(src.MediaType))
		if semi := strings.IndexByte(normMT, ';'); semi >= 0 {
			normMT = strings.TrimSpace(normMT[:semi])
		}
		if strings.HasPrefix(normMT, "image/") || strings.HasPrefix(normMT, "video/") {
			part, err := mediaPart(normMT, u)
			return "", part, err
		}
		return "", nil, fmt.Errorf("remote document url not supported for %q: send base64 or text source instead", src.MediaType)
	default:
		return "", nil, fmt.Errorf("unsupported document source type %q", src.Type)
	}
}

func sanitizeDocumentFilename(title, mimeType string, seq int) string {
	fallback := fmt.Sprintf("%d_%s", seq, inlineFileName(mimeType))
	trimDoc := func(s string) string {
		return strings.TrimFunc(s, func(r rune) bool {
			return r == '.' || r == '_' || unicode.IsSpace(r)
		})
	}
	clean := strings.Map(func(r rune) rune {
		if r == '/' || r == '\\' || unicode.IsControl(r) {
			return '_'
		}
		return r
	}, strings.TrimSpace(title))
	clean = trimDoc(clean)
	if clean == "" {
		return fallback
	}
	// 截断至 ≤200 字节并按 UTF-8 边界对齐，满足 file_input.go ≤255 字节校验。
	if len(clean) > 200 {
		var b strings.Builder
		for _, r := range clean {
			if b.Len()+len(string(r)) > 200 {
				break
			}
			b.WriteRune(r)
		}
		clean = trimDoc(b.String())
		if clean == "" {
			return fallback
		}
	}
	return clean
}

func anthropicToolChoiceToOpenAI(raw json.RawMessage) (interface{}, error) {
	trimmed := strings.TrimSpace(string(raw))
	if trimmed == "" || trimmed == "null" {
		return "auto", nil
	}
	var tc anthropicToolChoice
	if err := json.Unmarshal(raw, &tc); err != nil {
		return nil, fmt.Errorf("invalid tool_choice: %w", err)
	}
	switch strings.ToLower(strings.TrimSpace(tc.Type)) {
	case "", "auto":
		return "auto", nil
	case "any":
		return "required", nil
	case "none":
		return "none", nil
	case "tool":
		if strings.TrimSpace(tc.Name) == "" {
			return nil, fmt.Errorf("tool_choice type=tool requires name")
		}
		return map[string]interface{}{
			"type":     "function",
			"function": map[string]interface{}{"name": tc.Name},
		}, nil
	default:
		return nil, fmt.Errorf("unsupported tool_choice type %q", tc.Type)
	}
}

// parseToolInputObject 确保 Anthropic tool_use.input 永远是合法 JSON 对象（绝不回传字符串或 null），
// 并使用 json.Decoder.UseNumber 保留 >53 位大整数精度，避免参数损坏及多轮前缀哈希失配。
func parseToolInputObject(rawArgs string) (map[string]interface{}, string) {
	trimmed := strings.TrimSpace(rawArgs)
	if trimmed != "" {
		dec := json.NewDecoder(strings.NewReader(trimmed))
		dec.UseNumber()
		var obj map[string]interface{}
		if err := dec.Decode(&obj); err == nil && obj != nil {
			var extra interface{}
			if dec.Decode(&extra) == io.EOF {
				if b, err := json.Marshal(obj); err == nil {
					return obj, string(b)
				}
			}
		}
	}
	return map[string]interface{}{}, "{}"
}

func anthropicOutputTokens(text, reasoning string, toolCalls []ToolCall, taskSession bool) int {
	var parts []string
	if clean := stripDataURLs(text); clean != "" {
		parts = append(parts, clean)
	}
	for _, tc := range toolCalls {
		_, argsJSON := parseToolInputObject(tc.Function.Arguments)
		parts = append(parts, tc.Function.Name+" "+argsJSON)
	}
	out := 0
	if len(parts) > 0 {
		out = countTokens(strings.Join(parts, "\n"))
	}
	return out + thoughtsTokenCount(reasoning, taskSession)
}

func writeAnthropicError(w http.ResponseWriter, status int, errType, msg string) {
	writeJSON(w, status, map[string]interface{}{
		"type": "error",
		"error": map[string]string{
			"type":    errType,
			"message": msg,
		},
	})
}

func writeAnthropicCallError(w http.ResponseWriter, err error) {
	switch e := err.(type) {
	case *ModelDowngradedError:
		if e.RetryAfter > 0 {
			w.Header().Set("Retry-After", strconv.Itoa(int(math.Ceil(e.RetryAfter.Seconds()))))
		}
		writeAnthropicError(w, 429, "rate_limit_error", e.Error())
	case *RateLimitError:
		writeAnthropicError(w, 429, "rate_limit_error", e.Error())
	case *PromptTooLongError, *attachmentInputError:
		writeAnthropicError(w, 400, "invalid_request_error", e.Error())
	default:
		writeAnthropicError(w, 502, "api_error", "upstream error: "+err.Error())
	}
}

// anthropicThinkingSignature 为思考块生成确定性的非空不透明 base64 签名。
// Anthropic 客户端（如 pi-ai）会把 signature=="" 视为中断/非法思考块并降级成普通 text 块回放，
// 不仅把私有思考链污染进 assistant 正文，还会直接导致后续多轮前缀哈希全量 miss。
func anthropicThinkingSignature(sum [32]byte) string {
	return base64.StdEncoding.EncodeToString(sum[:24])
}

// anthropicSSEWriter 按官方 Anthropic Messages SSE 事件序列输出流式响应。
// 响应头懒发送：直到首次输出增量或保活 ping 才写 200，保证开流前失败仍能返回标准 HTTP 错误码。
type anthropicSSEWriter struct {
	w             http.ResponseWriter
	flusher       http.Flusher
	id            string
	model         string
	inputTokens   int
	started       bool
	nextIndex     int
	openBlock     string // "", "thinking", "text"
	openIndex     int
	openThinkHash hash.Hash
	textStarted   bool
	anyBlock      bool
}

func newAnthropicSSEWriter(w http.ResponseWriter, id, model string, inputTokens int) *anthropicSSEWriter {
	f, _ := w.(http.Flusher)
	return &anthropicSSEWriter{
		w:           w,
		flusher:     f,
		id:          id,
		model:       model,
		inputTokens: inputTokens,
	}
}

func (s *anthropicSSEWriter) Started() bool { return s.started }

func (s *anthropicSSEWriter) writeEvent(event string, payload interface{}) {
	b, _ := json.Marshal(payload)
	fmt.Fprintf(s.w, "event: %s\ndata: %s\n\n", event, b)
	if s.flusher != nil {
		s.flusher.Flush()
	}
}

func (s *anthropicSSEWriter) start() {
	if s.started {
		return
	}
	s.started = true
	s.w.Header().Set("Content-Type", "text/event-stream")
	s.w.Header().Set("Cache-Control", "no-cache")
	s.w.Header().Set("Connection", "keep-alive")
	s.w.Header().Set("X-Accel-Buffering", "no")
	s.w.Header().Set("Access-Control-Allow-Origin", "*")
	s.w.WriteHeader(200)
	s.writeEvent("message_start", map[string]interface{}{
		"type": "message_start",
		"message": map[string]interface{}{
			"id":            s.id,
			"type":          "message",
			"role":          "assistant",
			"content":       []interface{}{},
			"model":         s.model,
			"stop_reason":   nil,
			"stop_sequence": nil,
			"usage": map[string]int{
				"input_tokens":  s.inputTokens,
				"output_tokens": 0,
			},
		},
	})
}

func (s *anthropicSSEWriter) closeOpenBlock() {
	if s.openBlock == "" {
		return
	}
	if s.openBlock == "thinking" {
		var sum [32]byte
		if s.openThinkHash != nil {
			copy(sum[:], s.openThinkHash.Sum(nil))
			s.openThinkHash = nil
		}
		s.writeEvent("content_block_delta", map[string]interface{}{
			"type":  "content_block_delta",
			"index": s.openIndex,
			"delta": map[string]interface{}{
				"type":      "signature_delta",
				"signature": anthropicThinkingSignature(sum),
			},
		})
	}
	s.writeEvent("content_block_stop", map[string]interface{}{
		"type":  "content_block_stop",
		"index": s.openIndex,
	})
	s.openBlock = ""
}

func (s *anthropicSSEWriter) SendThinking(delta string) {
	if delta == "" || s.textStarted {
		// 正文块已开始输出后绝不中断并中插 thinking 块：Gemini 4 Neon 在流式正文阶段
		// 仍会间歇推送思考摘要更新，若切块会把 Markdown 行内代码/表格/链接从中间腰斩。
		return
	}
	s.start()
	if s.openBlock != "thinking" {
		s.closeOpenBlock()
		s.openIndex = s.nextIndex
		s.nextIndex++
		s.openBlock = "thinking"
		s.openThinkHash = sha256.New()
		s.anyBlock = true
		s.writeEvent("content_block_start", map[string]interface{}{
			"type":  "content_block_start",
			"index": s.openIndex,
			"content_block": map[string]interface{}{
				"type":      "thinking",
				"thinking":  "",
				"signature": "",
			},
		})
	}
	if s.openThinkHash != nil {
		_, _ = s.openThinkHash.Write([]byte(delta))
	}
	s.writeEvent("content_block_delta", map[string]interface{}{
		"type":  "content_block_delta",
		"index": s.openIndex,
		"delta": map[string]interface{}{
			"type":     "thinking_delta",
			"thinking": delta,
		},
	})
}

func (s *anthropicSSEWriter) SendText(delta string) {
	if delta == "" {
		return
	}
	s.textStarted = true
	s.start()
	if s.openBlock != "text" {
		s.closeOpenBlock()
		s.openIndex = s.nextIndex
		s.nextIndex++
		s.openBlock = "text"
		s.anyBlock = true
		s.writeEvent("content_block_start", map[string]interface{}{
			"type":  "content_block_start",
			"index": s.openIndex,
			"content_block": map[string]interface{}{
				"type": "text",
				"text": "",
			},
		})
	}
	s.writeEvent("content_block_delta", map[string]interface{}{
		"type":  "content_block_delta",
		"index": s.openIndex,
		"delta": map[string]interface{}{
			"type": "text_delta",
			"text": delta,
		},
	})
}

func (s *anthropicSSEWriter) SendToolCalls(tcs []ToolCall) {
	if len(tcs) == 0 {
		return
	}
	s.start()
	s.closeOpenBlock()
	for _, tc := range tcs {
		id := tc.ID
		if id == "" {
			id = "toolu_" + randHex(12)
		}
		_, argsJSON := parseToolInputObject(tc.Function.Arguments)
		idx := s.nextIndex
		s.nextIndex++
		s.anyBlock = true
		s.writeEvent("content_block_start", map[string]interface{}{
			"type":  "content_block_start",
			"index": idx,
			"content_block": map[string]interface{}{
				"type":  "tool_use",
				"id":    id,
				"name":  tc.Function.Name,
				"input": map[string]interface{}{},
			},
		})
		s.writeEvent("content_block_delta", map[string]interface{}{
			"type":  "content_block_delta",
			"index": idx,
			"delta": map[string]interface{}{
				"type":         "input_json_delta",
				"partial_json": argsJSON,
			},
		})
		s.writeEvent("content_block_stop", map[string]interface{}{
			"type":  "content_block_stop",
			"index": idx,
		})
	}
}

func (s *anthropicSSEWriter) Finish(stopReason string, outputTokens int) {
	s.start()
	s.closeOpenBlock()
	if !s.anyBlock {
		idx := s.nextIndex
		s.nextIndex++
		s.anyBlock = true
		s.writeEvent("content_block_start", map[string]interface{}{
			"type":          "content_block_start",
			"index":         idx,
			"content_block": map[string]interface{}{"type": "text", "text": ""},
		})
		s.writeEvent("content_block_stop", map[string]interface{}{
			"type":  "content_block_stop",
			"index": idx,
		})
	}
	s.writeEvent("message_delta", map[string]interface{}{
		"type": "message_delta",
		"delta": map[string]interface{}{
			"stop_reason":   stopReason,
			"stop_sequence": nil,
		},
		"usage": map[string]int{
			"output_tokens": outputTokens,
		},
	})
	s.writeEvent("message_stop", map[string]interface{}{"type": "message_stop"})
}

func (s *anthropicSSEWriter) Ping() {
	s.start()
	s.writeEvent("ping", map[string]interface{}{"type": "ping"})
}

func (s *anthropicSSEWriter) Fail(err error) {
	s.start()
	s.closeOpenBlock()
	errType := "api_error"
	switch err.(type) {
	case *ModelDowngradedError, *RateLimitError:
		errType = "rate_limit_error"
	case *PromptTooLongError, *attachmentInputError:
		errType = "invalid_request_error"
	}
	s.writeEvent("error", map[string]interface{}{
		"type": "error",
		"error": map[string]string{
			"type":    errType,
			"message": err.Error(),
		},
	})
}

func applyAnthropicThinkingOption(mc *ModelConfig, rawThinking, rawOutputConfig json.RawMessage) {
	if mc == nil || !supportsThinkingTiers(*mc) {
		return
	}
	var effort string
	if trimmedCfg := strings.TrimSpace(string(rawOutputConfig)); trimmedCfg != "" && trimmedCfg != "null" {
		var oc struct {
			Effort string `json:"effort"`
		}
		if json.Unmarshal(rawOutputConfig, &oc) == nil {
			effort = strings.TrimSpace(oc.Effort)
		}
	}
	trimmed := strings.TrimSpace(string(rawThinking))
	if trimmed != "" && trimmed != "null" {
		var opt struct {
			Type         string `json:"type"`
			BudgetTokens *int   `json:"budget_tokens"`
		}
		if json.Unmarshal(rawThinking, &opt) == nil {
			switch strings.ToLower(strings.TrimSpace(opt.Type)) {
			case "disabled":
				setThinkingWire(mc, thinkingNormal)
				return
			case "enabled", "adaptive":
				if effort != "" {
					if wire, ok := parseThinkingEffortLevel(effort); ok {
						setThinkingWire(mc, wire)
						return
					}
				}
				if opt.BudgetTokens != nil {
					setThinkingWire(mc, thinkingWireFromBudget(*opt.BudgetTokens))
					return
				}
				if strings.ToLower(strings.TrimSpace(opt.Type)) == "enabled" {
					setThinkingWire(mc, thinkingExtended)
				} else {
					setThinkingWire(mc, thinkingMedium)
				}
				return
			}
		}
	}
	if effort != "" {
		if wire, ok := parseThinkingEffortLevel(effort); ok {
			setThinkingWire(mc, wire)
			return
		}
	}
	applyDefaultThinkingTier(mc)
}

func handleAnthropicMessages(w http.ResponseWriter, r *http.Request) {
	if r.Method == http.MethodOptions {
		handleOptions(w, r)
		return
	}
	if r.Method != http.MethodPost {
		writeAnthropicError(w, 405, "invalid_request_error", "method not allowed")
		return
	}
	body, status, err := readAPIBody(w, r)
	if err != nil {
		errType := "invalid_request_error"
		if status == http.StatusRequestEntityTooLarge {
			errType = "request_too_large"
		}
		writeAnthropicError(w, status, errType, err.Error())
		return
	}
	var req anthropicRequest
	if err := json.Unmarshal(body, &req); err != nil {
		writeAnthropicError(w, 400, "invalid_request_error", "invalid JSON: "+err.Error())
		return
	}

	modelName, modelCfg, err := resolveModel(req.Model)
	if err != nil {
		writeAnthropicError(w, 400, "invalid_request_error", err.Error())
		return
	}
	applyAnthropicThinkingOption(&modelCfg, req.Thinking, req.OutputConfig)

	messages, tools, toolChoice, err := anthropicToOpenAI(&req)
	if err != nil {
		writeAnthropicError(w, 400, "invalid_request_error", err.Error())
		return
	}
	if err := rejectUnsupported(nil, messages); err != nil {
		writeAnthropicError(w, 400, "invalid_request_error", err.Error())
		return
	}

	multiTurn := useMultiTurn(modelCfg, messages)
	var images []pendingUpload
	if multiTurn {
		if err := validateImageSources(messages); err != nil {
			writeAnthropicError(w, 400, "invalid_request_error", err.Error())
			return
		}
	} else {
		images, err = collectImages(messages, "")
		if err != nil {
			writeAnthropicError(w, 400, "invalid_request_error", err.Error())
			return
		}
	}

	prompt, latest := messagesToPrompt(messages, tools, toolChoice)
	if strings.TrimSpace(prompt) == "" && len(images) == 0 && !(multiTurn && containsConversationImage(messages)) {
		writeAnthropicError(w, 400, "invalid_request_error", "empty messages")
		return
	}

	msgID := "msg_" + randHex(16)
	inputTokens := countTokens(prompt)

	var asw *anthropicSSEWriter
	var gate *toolFenceGate
	var onDelta, onReasoning func(string)
	var ka *streamKeepalive
	if req.Stream {
		asw = newAnthropicSSEWriter(w, msgID, modelName, inputTokens)
		onReasoning = asw.SendThinking
		if len(tools) == 0 {
			onDelta = asw.SendText
		} else {
			gate = newToolFenceGate(asw.SendText)
			onDelta = gate.Push
		}
		ka = startKeepalive(asw.Ping)
		onDelta, onReasoning = ka.guard(onDelta), ka.guard(onReasoning)
	}

	userScope := ""
	if req.Metadata != nil {
		userScope = req.Metadata.UserID
	}

	var text string
	var toolCalls []ToolCall
	var res *StreamResult
	if multiTurn {
		text, toolCalls, res, err = callGeminiConv(messages, modelCfg, tools, toolChoice, onDelta, onReasoning,
			conversationOptions{ctx: r.Context(), requestScope: conversationRequestScope(r, "", userScope)})
	} else {
		text, toolCalls, res, err = callGeminiCtx(r.Context(), prompt, latest, modelCfg, tools, images, onDelta, onReasoning)
	}
	ka.Stop()

	if err != nil {
		status := apiCallErrorStatus(err)
		recordRequest("messages", modelName, prompt, "", res, status, err.Error(), req.Stream)
		if asw != nil && asw.Started() {
			asw.Fail(err)
			return
		}
		writeAnthropicCallError(w, err)
		return
	}

	stopReason := "end_turn"
	if len(toolCalls) > 0 {
		stopReason = "tool_use"
	}
	reasoning, taskSession := "", false
	if res != nil {
		reasoning = res.Reasoning
		taskSession = res.TaskSession
	}
	outTokens := anthropicOutputTokens(text, reasoning, toolCalls, taskSession)
	recordRequest("messages", modelName, prompt, text, res, 200, "", req.Stream)

	if req.Stream {
		if reasoning != "" && !asw.textStarted {
			if rest := remainingOf(reasoning, res.EmittedReasoning); rest != "" {
				asw.SendThinking(rest)
			}
		}
		if rest := remainingOf(text, sentText(res, gate)); rest != "" {
			asw.SendText(rest)
		}
		if len(toolCalls) > 0 {
			asw.SendToolCalls(toolCalls)
		}
		asw.Finish(stopReason, outTokens)
		return
	}

	var content []map[string]interface{}
	if reasoning != "" {
		content = append(content, map[string]interface{}{
			"type":      "thinking",
			"thinking":  reasoning,
			"signature": anthropicThinkingSignature(sha256.Sum256([]byte(reasoning))),
		})
	}
	if text != "" {
		content = append(content, map[string]interface{}{
			"type": "text",
			"text": text,
		})
	}
	for _, tc := range toolCalls {
		id := tc.ID
		if id == "" {
			id = "toolu_" + randHex(12)
		}
		inputObj, _ := parseToolInputObject(tc.Function.Arguments)
		content = append(content, map[string]interface{}{
			"type":  "tool_use",
			"id":    id,
			"name":  tc.Function.Name,
			"input": inputObj,
		})
	}
	if len(content) == 0 {
		content = append(content, map[string]interface{}{
			"type": "text",
			"text": "",
		})
	}

	writeJSON(w, 200, map[string]interface{}{
		"id":            msgID,
		"type":          "message",
		"role":          "assistant",
		"model":         modelName,
		"content":       content,
		"stop_reason":   stopReason,
		"stop_sequence": nil,
		"usage": map[string]int{
			"input_tokens":  inputTokens,
			"output_tokens": outTokens,
		},
	})
}

func handleAnthropicCountTokens(w http.ResponseWriter, r *http.Request) {
	if r.Method == http.MethodOptions {
		handleOptions(w, r)
		return
	}
	if r.Method != http.MethodPost {
		writeAnthropicError(w, 405, "invalid_request_error", "method not allowed")
		return
	}
	body, status, err := readAPIBody(w, r)
	if err != nil {
		errType := "invalid_request_error"
		if status == http.StatusRequestEntityTooLarge {
			errType = "request_too_large"
		}
		writeAnthropicError(w, status, errType, err.Error())
		return
	}
	var req anthropicRequest
	if err := json.Unmarshal(body, &req); err != nil {
		writeAnthropicError(w, 400, "invalid_request_error", "invalid JSON: "+err.Error())
		return
	}
	if _, _, err := resolveModel(req.Model); err != nil {
		writeAnthropicError(w, 400, "invalid_request_error", err.Error())
		return
	}
	messages, tools, toolChoice, err := anthropicToOpenAI(&req)
	if err != nil {
		writeAnthropicError(w, 400, "invalid_request_error", err.Error())
		return
	}
	prompt, _ := messagesToPrompt(messages, tools, toolChoice)
	writeJSON(w, 200, map[string]int{"input_tokens": countTokens(prompt)})
}
