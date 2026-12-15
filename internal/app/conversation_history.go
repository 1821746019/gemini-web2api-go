package app

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"regexp"
	"sort"
	"strings"
)

type conversationOptions struct {
	ctx              context.Context
	requestScope     string
	normalizeToolIDs bool // Gemini permits clients to omit call/result IDs.
}

// conversationRequestScope separates local continuation state. prompt_cache_key
// is a client-supplied conversation namespace, not a Google prompt-cache control.
// Only a digest of credentials and caller identifiers is retained in memory.
func conversationRequestScope(r *http.Request, promptCacheKey, user string) string {
	credential := ""
	if h := r.Header.Get("Authorization"); strings.HasPrefix(h, "Bearer ") {
		credential = strings.TrimSpace(h[7:])
	}
	for _, candidate := range []string{r.Header.Get("x-api-key"), r.Header.Get("x-goog-api-key"), r.URL.Query().Get("key")} {
		if credential == "" {
			credential = strings.TrimSpace(candidate)
		}
	}
	path := r.URL.Path
	for _, action := range []string{":generateContent", ":streamGenerateContent"} {
		path = strings.TrimSuffix(path, action)
	}
	// Gemini 原生路径把模型名嵌在 URL 里（/v1beta/models/<model>），归一化后跨模型切换才能共享前缀树并走 KDNZr 分支。
	for _, prefix := range []string{"/v1beta/models/", "/v1/models/"} {
		if strings.HasPrefix(path, prefix) {
			path = strings.TrimSuffix(prefix, "/")
			break
		}
	}
	b, _ := json.Marshal([]string{path, credential, promptCacheKey, user})
	return hashStr(string(b))
}

// Decode numbers without float64 rounding: distinct large integer arguments
// must remain distinct. Invalid argument strings are compared byte-for-byte.
func canonicalToolArguments(s string) string {
	if s == "" {
		return "{}"
	}
	d := json.NewDecoder(strings.NewReader(s))
	d.UseNumber()
	var v interface{}
	if d.Decode(&v) != nil {
		return s
	}
	var extra interface{}
	if d.Decode(&extra) != io.EOF {
		return s
	}
	b, err := json.Marshal(v)
	if err != nil {
		return s
	}
	return string(b)
}

func conversationToolCalls(value interface{}) []ToolCall {
	b, err := json.Marshal(value)
	if err != nil {
		return nil
	}
	var calls []ToolCall
	if json.Unmarshal(b, &calls) != nil {
		return nil
	}
	for i := range calls {
		if calls[i].Type == "" {
			calls[i].Type = "function"
		}
		calls[i].Function.Arguments = canonicalToolArguments(calls[i].Function.Arguments)
	}
	return calls
}

func conversationCallMaps(calls []ToolCall) []interface{} {
	var result []interface{}
	for _, call := range calls {
		result = append(result, map[string]interface{}{
			"id": call.ID, "type": call.Type,
			"function": map[string]interface{}{"name": call.Function.Name, "arguments": call.Function.Arguments},
		})
	}
	return result
}

// Responses may replay one assistant turn as separate function_call/message
// items. Chat replays it as a single message. Normalize both to the same turn,
// including call identity/arguments rather than just the visible assistant text.
func normalizeConversationMessages(messages []map[string]interface{}) []map[string]interface{} {
	var result []map[string]interface{}
	names := map[string]string{}
	for _, source := range messages {
		role := getStr(source, "role")
		if role == "" {
			role = "user"
		}
		content := interface{}(contentToString(source["content"]))
		if hasConversationImage(source["content"]) {
			content = source["content"]
		}
		m := map[string]interface{}{"role": role, "content": content}
		for _, field := range []string{"name", "tool_call_id"} {
			if v := getStr(source, field); v != "" {
				m[field] = v
			}
		}
		calls := conversationToolCalls(source["tool_calls"])
		if len(calls) > 0 {
			m["tool_calls"] = conversationCallMaps(calls)
			for _, call := range calls {
				names[call.ID] = call.Function.Name
			}
		}
		if role == "tool" && getStr(m, "name") == "" {
			if name := names[getStr(m, "tool_call_id")]; name != "" {
				m["name"] = name
			}
		}
		if role == "assistant" && len(result) > 0 && getStr(result[len(result)-1], "role") == "assistant" {
			prev := result[len(result)-1]
			prev["content"] = contentToString(prev["content"]) + contentToString(m["content"])
			if len(calls) > 0 {
				all := append(conversationToolCalls(prev["tool_calls"]), calls...)
				prev["tool_calls"] = conversationCallMaps(all)
			}
			continue
		}
		result = append(result, m)
	}
	return result
}

func isConversationImage(part map[string]interface{}) bool {
	return strings.TrimSpace(imageSource(part)) != ""
}

func hasConversationImage(content interface{}) bool {
	parts, _ := content.([]interface{})
	for _, raw := range parts {
		part, _ := raw.(map[string]interface{})
		if isConversationImage(part) {
			return true
		}
	}
	return false
}

func containsConversationImage(messages []map[string]interface{}) bool {
	for _, message := range messages {
		if hasConversationImage(message["content"]) {
			return true
		}
	}
	return false
}

// Keep non-image attachments on the existing independent-request path.
func useMultiTurn(mc ModelConfig, messages []map[string]interface{}) bool {
	if !rtCfg().MultiTurn || mc.Tool != 0 {
		return false
	}
	for _, msg := range messages {
		parts, _ := msg["content"].([]interface{})
		for _, raw := range parts {
			part, _ := raw.(map[string]interface{})
			switch getStr(part, "type") {
			case "video_url", "input_video", "input_audio", "file", "input_file":
				return false
			}
		}
	}
	return true
}

// convScopeKey 标识可共享历史前缀树的会话作用域：
//   - 文本模型（Tool == 0）不再把模型 HexID/Mode 与思考档位 thinkWire 放进 scope，
//     以便在同会话中途切换模型或思考档位时命中同一前缀树并触发 KDNZr 分支，而不是重放全部历史；
//   - 工具定义/tool_choice 仍留在 scope 中，因为首轮工具调用协议指令已写入服务端历史；
//   - 媒体工具（Tool != 0）按工具位隔离，避免与文本对话互相命中。
func convScopeKey(mc ModelConfig, tools []map[string]interface{}, choice interface{}, requestScope string) string {
	var canonicalTools []string
	if len(tools) > 0 {
		canonicalTools = make([]string, 0, len(tools))
		for _, tool := range tools {
			tb, _ := json.Marshal(tool)
			canonicalTools = append(canonicalTools, string(tb))
		}
		sort.Strings(canonicalTools)
	}
	mode, forced := parseToolChoice(choice)
	modelHex, modelMode := "", 0
	if mc.Tool != 0 {
		modelHex, modelMode = mc.HexID, mc.Mode
	}
	b, _ := json.Marshal(struct {
		Version              int
		Caller, Model        string
		Mode, Tool           int
		Account              int64
		Tools                []string
		ToolMode, ForcedTool string
	}{2, requestScope, modelHex, modelMode, mc.Tool, mc.PinAccountID, canonicalTools, mode, forced})
	return hashStr(string(b))
}

var (
	ephemeralMetadataRe       = regexp.MustCompile(`(?s)(\n?)[ \t]*<ADDITIONAL_METADATA>.*?</ADDITIONAL_METADATA>[ \t]*(\n?)`)
	ephemeralSettingsRe       = regexp.MustCompile(`(?s)(\n?)[ \t]*<USER_SETTINGS_CHANGE>.*?</USER_SETTINGS_CHANGE>[ \t]*(\n?)`)
	sessionConvIDLineRe       = regexp.MustCompile(`(?m)^(\s*Conversation ID:\s*).+$`)
	sessionArtifactLineRe     = regexp.MustCompile(`(?m)^(\s*Artifact Directory Path:\s*).+$`)
	sessionWorkdirLineRe      = regexp.MustCompile(`(?m)^(\s*Command Working Directory:\s*).+$`)
	sessionLocalTimeLineRe = regexp.MustCompile(`(?m)^(\s*The current local time is:\s*).+$`)
	sessionWorkspacesBlkRe = regexp.MustCompile(`(?m)^(\s*Active Workspaces:\r?\n)(?:[ \t]*-[^\r\n]*(?:\r?\n|$))+`)
)

func stripEphemeralBlock(s string, re *regexp.Regexp) string {
	for {
		loc := re.FindStringSubmatchIndex(s)
		if loc == nil {
			return s
		}
		leadNL := s[loc[2]:loc[3]] == "\n"
		trailNL := s[loc[4]:loc[5]] == "\n"
		repl := ""
		if leadNL && trailNL {
			repl = "\n"
		}
		s = s[:loc[0]] + repl + s[loc[1]:]
	}
}

// normalizeSystemForPrefix strips session-scoped volatile fields (such as Conversation ID,
// Artifact Directory Path, workspace/workdir paths, and timestamps) from system prompts so
// forked or rewound sessions of the same agent still match the parent's conversation prefix.
func normalizeSystemForPrefix(s string) string {
	if s == "" {
		return ""
	}
	s = strings.ReplaceAll(s, "\r\n", "\n")
	s = stripEphemeralBlock(s, ephemeralMetadataRe)
	s = stripEphemeralBlock(s, ephemeralSettingsRe)
	s = sessionConvIDLineRe.ReplaceAllString(s, "${1}<session>")
	s = sessionArtifactLineRe.ReplaceAllString(s, "${1}<session>")
	s = sessionWorkdirLineRe.ReplaceAllString(s, "${1}<session>")
	s = sessionLocalTimeLineRe.ReplaceAllString(s, "${1}<time>")
	s = sessionWorkspacesBlkRe.ReplaceAllString(s, "${1}- <workspace>\n")
	return strings.TrimSpace(s)
}

// normalizeUserForPrefix removes ephemeral metadata blocks that clients may inject or omit
// when replaying historical user turns across forks or rewinds.
func normalizeUserForPrefix(s string) string {
	if s == "" {
		return ""
	}
	s = strings.ReplaceAll(s, "\r\n", "\n")
	s = stripEphemeralBlock(s, ephemeralMetadataRe)
	s = stripEphemeralBlock(s, ephemeralSettingsRe)
	return strings.TrimSpace(s)
}

// extractSessionMeta extracts the session-scoped path/ID blocks that normalizeSystemForPrefix
// masks out, keeping only a tiny summary (~200B) in convState instead of the full system prompt.
func extractSessionMeta(messages []map[string]interface{}) string {
	var parts []string
	for _, m := range messages {
		if getStr(m, "role") == "system" {
			if c := contentToString(m["content"]); c != "" {
				parts = append(parts, c)
			}
		}
	}
	if len(parts) == 0 {
		return ""
	}
	return strings.Join(systemSessionLines(strings.Join(parts, "\n\n")), "\n\n")
}

// systemSessionLines extracts the session-scoped path/ID blocks that normalizeSystemForPrefix
// masks out, so a forked/rewound continuation can notify the model if they changed.
func systemSessionLines(sys string) []string {
	sys = strings.ReplaceAll(sys, "\r\n", "\n")
	var blocks []string
	for _, re := range []*regexp.Regexp{sessionConvIDLineRe, sessionArtifactLineRe, sessionWorkdirLineRe} {
		for _, m := range re.FindAllString(sys, -1) {
			blocks = append(blocks, strings.TrimSpace(m))
		}
	}
	for _, m := range sessionWorkspacesBlkRe.FindAllString(sys, -1) {
		blocks = append(blocks, strings.TrimSpace(m))
	}
	return blocks
}

// systemContextDiff returns a compact update notice when a forked or rewound session
// changes session-scoped metadata (Conversation ID, Artifact Directory Path, workspace)
// relative to the parent conversation's saved session metadata.
func systemContextDiff(prevMeta, currMeta string) string {
	if prevMeta == "" || currMeta == "" || prevMeta == currMeta {
		return ""
	}
	prevBlocks := strings.Split(prevMeta, "\n\n")
	currBlocks := strings.Split(currMeta, "\n\n")
	prevSet := make(map[string]bool, len(prevBlocks))
	for _, b := range prevBlocks {
		if b != "" {
			prevSet[b] = true
		}
	}
	var changed []string
	for _, b := range currBlocks {
		if b != "" && !prevSet[b] {
			changed = append(changed, b)
		}
	}
	if len(changed) == 0 {
		return ""
	}
	return "[System context update]:\n" + strings.Join(changed, "\n")
}

func declaredToolNameSet(tools []map[string]interface{}) map[string]bool {
	if len(tools) == 0 {
		return nil
	}
	names := make(map[string]bool, len(tools))
	for _, tool := range tools {
		fn := tool
		if t, ok := tool["type"].(string); ok && t == "function" {
			if f, ok := tool["function"].(map[string]interface{}); ok {
				fn = f
			}
		}
		if name := getStr(fn, "name"); name != "" {
			names[name] = true
		}
	}
	return names
}

// unwrapToolCallBridgeEntries flattens Hermes's deferred-tool bridge envelope
// (`name == "tool_call"`, arguments `{"calls": [{"name": ..., "arguments": ...}, ...]}`
// or legacy `{"name": ..., "arguments": ...}`) into its logical inner tool calls.
//
// Hermes performs two in-place rewrites on assistant tool_calls before persisting and
// replaying them on the next API turn:
//  1. expand_local_tool_batches splits a multi-entry `tool_call(calls=[A, B])` into
//     separate single-entry `tool_call(calls=[A])` + `tool_call(calls=[B])` calls and
//     mints a fresh deterministic call_id for entries >= 1.
//  2. _route_deferred_call wraps a direct call to an undeclared deferred tool `foo(A)`
//     into `tool_call(calls=[{"name": "foo", "arguments": A}])`.
//
// Canonicalizing both shapes to the same flattened sequence (with cleared wire IDs on
// bridge entries) keeps prefix hashes stable across turns without touching wire payloads.
func unwrapToolCallBridgeEntries(argsJSON string) ([]ToolCall, bool) {
	dec := json.NewDecoder(strings.NewReader(argsJSON))
	dec.UseNumber()
	var outer map[string]interface{}
	if err := dec.Decode(&outer); err != nil || outer == nil {
		return nil, false
	}
	var extra interface{}
	if dec.Decode(&extra) != io.EOF {
		return nil, false
	}
	rawCalls, hasCalls := outer["calls"]
	if !hasCalls || rawCalls == nil {
		name := strings.TrimSpace(getStr(outer, "name"))
		if name == "" {
			return nil, false
		}
		rawCalls = []interface{}{map[string]interface{}{"name": name, "arguments": outer["arguments"]}}
	}
	if s, ok := rawCalls.(string); ok {
		d2 := json.NewDecoder(strings.NewReader(s))
		d2.UseNumber()
		var parsed interface{}
		if err := d2.Decode(&parsed); err != nil {
			return nil, false
		}
		rawCalls = parsed
	}
	if m, ok := rawCalls.(map[string]interface{}); ok {
		rawCalls = []interface{}{m}
	}
	arr, ok := rawCalls.([]interface{})
	if !ok || len(arr) == 0 {
		return nil, false
	}
	out := make([]ToolCall, 0, len(arr))
	for _, item := range arr {
		entry, ok := item.(map[string]interface{})
		if !ok {
			return nil, false
		}
		name := strings.TrimSpace(getStr(entry, "name"))
		if name == "" || name == "tool_call" {
			return nil, false
		}
		rawArgs := entry["arguments"]
		var canonArgs string
		switch v := rawArgs.(type) {
		case nil:
			canonArgs = "{}"
		case string:
			trimmed := strings.TrimSpace(v)
			if trimmed == "" {
				canonArgs = "{}"
			} else {
				canonArgs = canonicalToolArguments(trimmed)
			}
		case map[string]interface{}:
			b, err := json.Marshal(v)
			if err != nil {
				return nil, false
			}
			canonArgs = string(b)
		default:
			return nil, false
		}
		out = append(out, ToolCall{
			ID:   "",
			Type: "function",
			Function: ToolCallFunction{
				Name:      name,
				Arguments: canonArgs,
			},
		})
	}
	return out, len(out) > 0
}

func canonicalPrefixToolCalls(calls []ToolCall, declaredTools map[string]bool) []ToolCall {
	if len(calls) == 0 || !declaredTools["tool_call"] {
		return calls
	}
	out := make([]ToolCall, 0, len(calls))
	for _, call := range calls {
		if call.Function.Name == "tool_call" {
			if unwrapped, ok := unwrapToolCallBridgeEntries(call.Function.Arguments); ok {
				out = append(out, unwrapped...)
				continue
			}
		} else if !declaredTools[call.Function.Name] {
			// Direct call to a deferred tool not listed in declaredTools: Hermes's
			// _route_deferred_call wraps it in `tool_call(calls=[...])` before replay.
			out = append(out, ToolCall{
				ID:   "",
				Type: call.Type,
				Function: ToolCallFunction{
					Name:      call.Function.Name,
					Arguments: canonicalToolArguments(call.Function.Arguments),
				},
			})
			continue
		}
		out = append(out, call)
	}
	return out
}

// Incremental hashing is linear in history size, even with many new messages.
// JSON frames preserve message boundaries even when text contains separators.
func convPrefixKeys(messages []map[string]interface{}, scope string, normalizeToolIDs ...bool) []string {
	norm := len(normalizeToolIDs) > 0 && normalizeToolIDs[0]
	return convPrefixKeysWithTools(messages, scope, norm, nil)
}

func convPrefixKeysWithTools(messages []map[string]interface{}, scope string, normalizeToolIDs bool, declaredTools map[string]bool) []string {
	h := sha256.New()
	h.Write([]byte(scope + "\n"))
	var keys []string
	messages = normalizeConversationMessages(messages)
	if normalizeToolIDs {
		messages = conversationWithoutWireIDs(messages)
	}
	for _, m := range messages {
		frame := make(map[string]interface{}, len(m)+1)
		for k, v := range m {
			frame[k] = v
		}
		if declaredTools["tool_call"] && getStr(m, "role") == "assistant" {
			if calls := conversationToolCalls(m["tool_calls"]); len(calls) > 0 {
				frame["tool_calls"] = conversationCallMaps(canonicalPrefixToolCalls(calls, declaredTools))
			}
		}
		var text string
		if parts, ok := m["content"].([]interface{}); ok {
			var images []string
			for _, raw := range parts {
				part, _ := raw.(map[string]interface{})
				if isConversationImage(part) {
					payload, _ := json.Marshal(part)
					images = append(images, hashStr(string(payload)))
				}
			}
			text = contentToString(parts)
			frame["images"] = images
		} else {
			text = contentToString(m["content"])
		}
		switch getStr(m, "role") {
		case "system":
			text = normalizeSystemForPrefix(text)
		case "user", "":
			text = normalizeUserForPrefix(text)
		case "assistant":
			text = strings.TrimSpace(text)
		}
		frame["content"] = text
		b, _ := json.Marshal(frame)
		h.Write(b)
		h.Write([]byte{'\n'})
		keys = append(keys, hex.EncodeToString(h.Sum(nil)))
	}
	return keys
}

// Gemini functionCall/functionResponse IDs are optional. Match their logical
// positions for fingerprinting only; preserve actual IDs in prompts/responses.
// Explicit result IDs still determine the association when results are reordered.
func conversationWithoutWireIDs(messages []map[string]interface{}) []map[string]interface{} {
	ids := map[string]string{}
	names := map[string][]string{}
	used := map[string]bool{}
	callIndex := 0
	for _, m := range messages {
		calls := conversationToolCalls(m["tool_calls"])
		for i := range calls {
			id := fmt.Sprintf("call_%d", callIndex)
			callIndex++
			if calls[i].ID != "" {
				ids[calls[i].ID] = id
			}
			names[calls[i].Function.Name] = append(names[calls[i].Function.Name], id)
			calls[i].ID = id
		}
		if len(calls) > 0 {
			m["tool_calls"] = conversationCallMaps(calls)
		}
		if getStr(m, "role") != "tool" {
			continue
		}
		wireID := getStr(m, "tool_call_id")
		id := ids[wireID]
		if id == "" && wireID == "" {
			for _, candidate := range names[getStr(m, "name")] {
				if !used[candidate] {
					id = candidate
					break
				}
			}
		}
		if id != "" {
			m["tool_call_id"] = id
			used[id] = true
		}
	}
	return messages
}

func conversationMessagesWithReply(messages []map[string]interface{}, text string, calls []ToolCall) []map[string]interface{} {
	reply := map[string]interface{}{"role": "assistant", "content": text}
	if len(calls) > 0 {
		reply["tool_calls"] = conversationCallMaps(calls)
	}
	full := append(append([]map[string]interface{}{}, messages...), reply)
	return normalizeConversationMessages(full)
}
