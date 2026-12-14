package app

import (
	"encoding/json"
	"strings"
	"testing"
)

// feed 按给定的切法把整段文本喂进闸门，返回实际发给客户端的内容。
// 切法要能任意变化：上游帧边界落在哪儿完全不由我们决定，闸门的结果不能因此不同。
func feed(t *testing.T, chunks []string) string {
	t.Helper()
	var got strings.Builder
	g := newToolFenceGate(func(s string) { got.WriteString(s) })
	for _, c := range chunks {
		g.Push(c)
	}
	if got.String() != g.Sent() {
		t.Fatalf("Sent() 和实际发出的对不上: %q vs %q", g.Sent(), got.String())
	}
	return got.String()
}

// 逐字节喂是最狠的切法：每个字符都是一个新帧，半截围栏必然出现在帧边界上。
func chars(s string) []string {
	var out []string
	for _, r := range s {
		out = append(out, string(r))
	}
	return out
}

func TestToolFenceGate(t *testing.T) {
	cases := []struct {
		name string
		full string
		want string
	}{
		{"没有围栏就原样发", "你好，今天天气不错。", "你好，今天天气不错。"},
		{
			"围栏前后的正文都要发，围栏本身扣住",
			"让我查一下。\n```tool_call\n{\"name\": \"get_weather\", \"arguments\": {}}\n```\n查完了。",
			"让我查一下。\n\n查完了。",
		},
		{
			"整段都是围栏则一个字都不发",
			"```tool_call\n{\"name\": \"f\", \"arguments\": {}}\n```",
			"",
		},
		{
			"连着两个围栏",
			"a\n```tool_call\n{\"name\":\"f\"}\n```\nb\n```tool_call\n{\"name\":\"g\"}\n```\nc",
			"a\n\nb\n\nc",
		},
		{
			// 普通代码块不是 tool_call，不能扣住
			"普通代码块照常发",
			"看这段：\n```python\nprint(1)\n```\n就这样。",
			"看这段：\n```python\nprint(1)\n```\n就这样。",
		},
		{
			// 参数的字符串里带 ```：闭合围栏是 JSON 结束之后那个，不是第一个
			"参数里带代码块",
			"写文件。\n```tool_call\n" + fencedArgsCall + "\n```\n写好了。",
			"写文件。\n\n写好了。",
		},
		{
			// JSON 写坏了：流式判定不了闭合位置，围栏之后全部扣住，收尾由 remainingOf 补
			// （见 TestToolFenceGateBrokenFenceTail）
			"围栏里 JSON 写坏了",
			"a\n```tool_call\n{\"name\": f}\n```\nb",
			"a\n",
		},
	}

	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			// 三种切法结果必须一致
			if got := feed(t, []string{c.full}); got != c.want {
				t.Errorf("整段喂: 得到 %q，期望 %q", got, c.want)
			}
			if got := feed(t, chars(c.full)); got != c.want {
				t.Errorf("逐字符喂: 得到 %q，期望 %q", got, c.want)
			}
			mid := len(c.full) / 2
			for mid < len(c.full) && !isRuneStart(c.full[mid]) {
				mid++
			}
			if got := feed(t, []string{c.full[:mid], c.full[mid:]}); got != c.want {
				t.Errorf("对半喂: 得到 %q，期望 %q", got, c.want)
			}
		})
	}
}

func isRuneStart(b byte) bool { return b&0xC0 != 0x80 }

// 闸门发出去的内容 + parseToolCalls 的最终文本，必须能拼回同一份正文 ——
// 这是流式和非流式结果一致的判据。
func TestToolFenceGateMatchesParse(t *testing.T) {
	full := "让我查一下。\n```tool_call\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"London\"}}\n```\n查完了。"

	streamed := feed(t, chars(full))
	final, calls := parseToolCalls(full)

	if len(calls) != 1 || calls[0].Function.Name != "get_weather" {
		t.Fatalf("工具调用没解析出来: %+v", calls)
	}
	// 流式发出的可能比最终文本多首尾空白（parseToolCalls 收尾会 TrimSpace）。
	if strings.TrimSpace(streamed) != final {
		t.Errorf("流式发出 %q，最终文本 %q", strings.TrimSpace(streamed), final)
	}
}

// fencedArgsCall 是一次写文件调用，content 里有两个 markdown 代码块（实测模型就这么吐：
// ``` 原样出现在 JSON 字符串里，换行和引号正常转义）。
const fencedArgsCall = `{"name": "write_file", "arguments": {"path": "README.md", "content": "# Foo\n\n` +
	"```" + `bash\npip install foo\n` + "```" + `\n\n` + "```" + `python\nprint(\"hi\")\n` + "```" + `\n"}}`

// 参数里的 ``` 不能把调用截断：要解析出完整参数，正文里不能漏出半截 JSON，
// 流式发出的和最终文本要一致。
func TestToolCallWithFencedArgs(t *testing.T) {
	full := "写文件。\n```tool_call\n" + fencedArgsCall + "\n```\n写好了。"
	final, calls := parseToolCalls(full)
	if len(calls) != 1 || calls[0].Function.Name != "write_file" {
		t.Fatalf("工具调用没解析出来: %+v，正文 %q", calls, final)
	}
	var args map[string]string
	if err := json.Unmarshal([]byte(calls[0].Function.Arguments), &args); err != nil {
		t.Fatalf("参数不是合法 JSON: %v", err)
	}
	if want := "# Foo\n\n```bash\npip install foo\n```\n\n```python\nprint(\"hi\")\n```\n"; args["content"] != want {
		t.Errorf("content 得到 %q，期望 %q", args["content"], want)
	}
	if final != "写文件。\n\n写好了。" {
		t.Errorf("最终正文 %q", final)
	}
	if streamed := feed(t, chars(full)); strings.TrimSpace(streamed) != final {
		t.Errorf("流式发出 %q，最终文本 %q", streamed, final)
	}
}

// 未闭合的围栏：闸门扣住不发，最终文本里也去掉，丢弃原因写明没闭合。
// 只剩这个围栏时正文为空，callGemini 按坏围栏报错，不把半截 JSON 当正文返回。
func TestToolFenceGateUnclosed(t *testing.T) {
	full := "开始了。\n```tool_call\n{\"name\": \"f\""
	streamed := feed(t, chars(full))
	if streamed != "开始了。\n" {
		t.Fatalf("扣住的部分不对: %q", streamed)
	}
	final, calls, why := parseToolCallsDiag(full)
	if len(calls) != 0 || final != "开始了。" {
		t.Fatalf("未闭合围栏: 正文 %q，调用 %+v", final, calls)
	}
	if !strings.Contains(why, "not closed") {
		t.Errorf("丢弃原因 %q", why)
	}
	if rest := remainingOf(final, streamed); strings.Contains(rest, "tool_call") || strings.Contains(rest, "name") {
		t.Errorf("收尾补发漏出了围栏: %q", rest)
	}
	if text, calls, why := parseToolCallsDiag("```tool_call\n{\"name\": \"f\", \"arguments\": {\"x\": "); text != "" || len(calls) != 0 || why == "" {
		t.Errorf("只有未闭合围栏: text=%q calls=%d why=%q", text, len(calls), why)
	}
}

// 写坏的围栏只有一个 ```：它就是闭合，后面的正文照常保留，流式收尾补发的能接上。
func TestToolFenceGateBrokenFenceTail(t *testing.T) {
	full := "a\n```tool_call\n{\"name\": f}\n```\nb"
	streamed := feed(t, chars(full))
	final, calls := parseToolCalls(full)
	if len(calls) != 0 || final != "a\n\nb" {
		t.Fatalf("正文 %q，调用 %+v", final, calls)
	}
	if got := streamed + remainingOf(final, streamed); got != final {
		t.Errorf("流式发出 + 收尾补发 = %q，最终文本 %q", got, final)
	}
}

// #97：参数字符串里带裸换行（严格解析不过、要靠修复），同时嵌了 ```mermaid 代码块。
// 旧判据在第一个 ``` 处截断，后半截 "mermaid\ngraph TD…" 当正文漏出去、调用丢了。
func TestToolCallFencedArgsNeedsRepair(t *testing.T) {
	call := "{\"name\": \"write_file\", \"arguments\": {\"path\": \"a.md\", \"content\": \"# 图\n```mermaid\ngraph TD\n  A-->B\n```\n结束\"}}"
	full := "写文件。\n```tool_call\n" + call + "\n```\n写好了。"
	final, calls := parseToolCalls(full)
	if len(calls) != 1 || calls[0].Function.Name != "write_file" {
		t.Fatalf("工具调用没解析出来: %+v，正文 %q", calls, final)
	}
	var args map[string]string
	if err := json.Unmarshal([]byte(calls[0].Function.Arguments), &args); err != nil {
		t.Fatalf("参数不是合法 JSON: %v", err)
	}
	if want := "# 图\n```mermaid\ngraph TD\n  A-->B\n```\n结束"; args["content"] != want {
		t.Errorf("content 得到 %q，期望 %q", args["content"], want)
	}
	if final != "写文件。\n\n写好了。" {
		t.Errorf("最终正文 %q", final)
	}
	for _, chunks := range [][]string{{full}, chars(full)} {
		streamed := feed(t, chunks)
		if strings.Contains(streamed, "mermaid") {
			t.Errorf("流式漏出了参数: %q", streamed)
		}
		if got := strings.TrimSpace(streamed + remainingOf(final, streamed)); got != final {
			t.Errorf("流式 + 收尾 = %q，最终文本 %q", got, final)
		}
	}
}

// 参数里带代码块、而且怎么修都解析不了：取最后一个 ``` 当闭合，不漏半截参数。
func TestToolCallFencedArgsUnparseable(t *testing.T) {
	full := "前文\n```tool_call\n{\"name\": \"w\", \"content\": \"```mermaid\ngraph\n```\" oops}\n```\n后文"
	final, calls, why := parseToolCallsDiag(full)
	if len(calls) != 0 || final != "前文\n\n后文" || why == "" {
		t.Errorf("正文 %q，调用 %d，原因 %q", final, len(calls), why)
	}
}

func TestPartialPrefixLen(t *testing.T) {
	m := toolFenceOpen // "```tool_call"
	for _, c := range []struct {
		s    string
		want int
	}{
		{"abc", 0},
		{"abc`", 1},
		{"abc``", 2},
		{"abc```", 3},
		{"abc```tool_c", 9},
		{"", 0},
		{"中文`", 1}, // 切点必须落在 ASCII 上，不能劈开多字节字符
		{"中文", 0},
	} {
		if got := partialPrefixLen(c.s, m); got != c.want {
			t.Errorf("partialPrefixLen(%q) = %d，期望 %d", c.s, got, c.want)
		}
	}
}

// 围栏里 arguments 缺失、为 null、换了键名、平铺、二次编码时，参数都要整理成 JSON 对象，
// 绝不能是 "null"（OpenAI 客户端会拒收）；没有工具名的围栏丢弃，不发半个调用（#69）。
func TestParseToolCallsArgsShapes(t *testing.T) {
	cases := []struct {
		fence    string
		wantName string // 空 = 期望丢弃
		wantArgs string
	}{
		{`{"name":"pwsh","arguments":{"command":"Get-Date"}}`, "pwsh", `{"command":"Get-Date"}`},
		{`{"name":"pwsh"}`, "pwsh", `{}`},
		{`{"name":"pwsh","arguments":null}`, "pwsh", `{}`},
		{`{"name":"pwsh","parameters":{"command":"ls"}}`, "pwsh", `{"command":"ls"}`},
		{`{"name":"pwsh","command":"pwd"}`, "pwsh", `{"command":"pwd"}`},
		{`{"name":"pwsh","arguments":"{\"command\":\"echo hi\"}"}`, "pwsh", `{"command":"echo hi"}`},
		{`{"tool":"read_file","input":{"path":"/a"}}`, "read_file", `{"path":"/a"}`},
		{`{"type":"function","function":{"name":"f","arguments":"{\"a\":1}"}}`, "f", `{"a":1}`},
		{`{"name":"pwsh","arguments":{"command":"ls"},"input":{"x":1}}`, "pwsh", `{"command":"ls"}`},
		{`{"arguments":{"command":"x"}}`, "", ""},
		{`null`, "", ""},
	}
	for _, c := range cases {
		text, calls := parseToolCalls("前文\n```tool_call\n" + c.fence + "\n```")
		if text != "前文" {
			t.Errorf("%s: 正文 = %q", c.fence, text)
		}
		if c.wantName == "" {
			if len(calls) != 0 {
				t.Errorf("%s: 应丢弃，得到 %+v", c.fence, calls)
			}
			continue
		}
		if len(calls) != 1 {
			t.Fatalf("%s: 得到 %d 个调用", c.fence, len(calls))
		}
		f := calls[0].Function
		if f.Name != c.wantName || f.Arguments != c.wantArgs {
			t.Errorf("%s: 得到 name=%q args=%s，期望 name=%q args=%s", c.fence, f.Name, f.Arguments, c.wantName, c.wantArgs)
		}
		var m map[string]interface{}
		if err := json.Unmarshal([]byte(f.Arguments), &m); err != nil || m == nil {
			t.Errorf("%s: args 不是 JSON 对象：%s", c.fence, f.Arguments)
		}
	}
}

// 回复只有一个解析不了的围栏时，parseToolCalls 返回空正文、无调用。
// callGemini / callGeminiConv 都要把这种结果当失败，不能回 200 + content:null。
func TestParseToolCallsOnlyBadFenceIsEmpty(t *testing.T) {
	for _, body := range []string{`{"arguments":{"command":"x"}}`, `{"name":`} {
		text, calls := parseToolCalls("```tool_call\n" + body + "\n```")
		if text != "" || len(calls) != 0 {
			t.Errorf("body %q: got text=%q calls=%d, want empty", body, text, len(calls))
		}
	}
}

func TestParseAndGateParallelToolCalls(t *testing.T) {
	t.Run("multiple separate fences", func(t *testing.T) {
		full := "```tool_call\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.go\"}}\n```\n" +
			"```tool_call\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"b.go\"}}\n```"
		if got := feed(t, chars(full)); strings.TrimSpace(got) != "" {
			t.Fatalf("gate leaked text: %q", got)
		}
		text, calls := parseToolCalls(full)
		if text != "" || len(calls) != 2 || calls[0].Function.Name != "read_file" || calls[1].Function.Arguments != `{"path":"b.go"}` {
			t.Fatalf("unexpected parse result: text=%q calls=%+v", text, calls)
		}
	})

	t.Run("json array inside single fence", func(t *testing.T) {
		full := "checking\n```tool_call\n[{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.go\"}},{\"name\":\"search\",\"arguments\":{\"q\":\"foo\"}}]\n```\ndone"
		streamed := feed(t, chars(full))
		text, calls := parseToolCalls(full)
		if strings.TrimSpace(streamed) != "checking\n\ndone" {
			t.Fatalf("streamed mismatch: %q", streamed)
		}
		if text != "checking\n\ndone" || len(calls) != 2 || calls[0].Function.Name != "read_file" || calls[1].Function.Name != "search" {
			t.Fatalf("array parse mismatch: text=%q calls=%+v", text, calls)
		}
	})

	t.Run("ndjson multiple objects inside single fence with embedded backticks", func(t *testing.T) {
		full := "start\n```tool_call\n" +
			`{"name":"read_file","arguments":{"path":"a.go"}}` + "\n" +
			fencedArgsCall + "\n```\nend"
		streamed := feed(t, chars(full))
		text, calls := parseToolCalls(full)
		if strings.TrimSpace(streamed) != "start\n\nend" {
			t.Fatalf("ndjson streamed mismatch: %q", streamed)
		}
		if text != "start\n\nend" || len(calls) != 2 || calls[0].Function.Name != "read_file" || calls[1].Function.Name != "write_file" {
			t.Fatalf("ndjson parse mismatch: text=%q calls=%+v", text, calls)
		}
	})

	t.Run("json array with cite marker and bare newline repair", func(t *testing.T) {
		full := "```tool_call\n[cite: 1][{\"name\":\"f1\",\"arguments\":{\"s\":\"line1\nline2\"}},{\"name\":\"f2\",\"arguments\":{}}]\n```"
		text, calls := parseToolCalls(full)
		if text != "" || len(calls) != 2 || calls[0].Function.Name != "f1" || calls[1].Function.Name != "f2" {
			t.Fatalf("repaired array mismatch: text=%q calls=%+v", text, calls)
		}
	})

	t.Run("json array with embedded backticks and streaming gate", func(t *testing.T) {
		full := "before\n```tool_call\n[" + fencedArgsCall + `,{"name":"read_file","arguments":{"path":"b.go"}}]` + "\n```\nafter"
		streamed := feed(t, chars(full))
		text, calls := parseToolCalls(full)
		if strings.TrimSpace(streamed) != "before\n\nafter" {
			t.Fatalf("array embedded backticks streamed mismatch: %q", streamed)
		}
		if text != "before\n\nafter" || len(calls) != 2 || calls[0].Function.Name != "write_file" || calls[1].Function.Name != "read_file" {
			t.Fatalf("array embedded backticks parse mismatch: text=%q calls=%+v", text, calls)
		}
	})

	t.Run("prompt instructs per-call blocks and forbids built-in sandbox", func(t *testing.T) {
		prompt := buildPrompt(
			[]map[string]interface{}{{"role": "user", "content": "read two files"}},
			conversationTestTools(),
			"auto",
		)
		if strings.Contains(prompt, "do not output more than one tool_call") {
			t.Fatalf("prompt must no longer forbid parallel tool calls")
		}
		for _, want := range []string{
			"Parallel tool calls ARE supported",
			"one JSON object per block",
			"local agent session",
			"NEVER invoke your built-in Linux sandbox",
			"NEVER call your built-in Linux sandbox",
		} {
			if !strings.Contains(prompt, want) {
				t.Fatalf("prompt missing %q:\n%s", want, prompt)
			}
		}
	})

	t.Run("assistant history formats multi-tool turn as separate blocks", func(t *testing.T) {
		msgs := []map[string]interface{}{
			{"role": "user", "content": "check two files"},
			{
				"role":    "assistant",
				"content": "",
				"tool_calls": []interface{}{
					conversationTestCall("c1", "read_file", `{"path":"a.go"}`),
					conversationTestCall("c2", "read_file", `{"path":"b.go"}`),
				},
			},
			{"role": "tool", "name": "read_file", "tool_call_id": "c1", "content": "A"},
			{"role": "tool", "name": "read_file", "tool_call_id": "c2", "content": "B"},
		}
		got := buildPrompt(msgs, nil, nil)
		if strings.Count(got, "```tool_call") != 2 {
			t.Fatalf("expected multi-tool assistant history to use 2 separate tool_call fences, got %d:\n%s", strings.Count(got, "```tool_call"), got)
		}
	})
}

func TestToolFenceIgnoresInlineProseMentions(t *testing.T) {
	cases := []struct {
		name string
		full string
	}{
		{
			name: "four-backtick inline tool_call in Chinese prose (screenshot repro)",
			full: "2. 系统指令与行为规范\n1. 本地宿主执行指令（最高优先级）：要求始终作为本地代理在宿主机执行，通过 ````tool_call```` 代码块调用已声明的工具。\n2. 其它规则：继续完整输出，不能截断。",
		},
		{
			name: "four-backtick wrapped triple-backtick inline tool_call",
			full: "通过 ```` ```tool_call``` ```` 围栏调用宿主工具，然后输出后续章节。\n\n### 第三节\n全部内容完整保留。",
		},
		{
			name: "inline triple-backtick tool_call in prose",
			full: "Emit a ```tool_call``` block to invoke host tools.\nNext section continues normally.",
		},
		{
			name: "inline unclosed prose mention followed by text",
			full: "协议说明：使用 ```tool_call 围栏执行命令，不会吞掉后面内容。",
		},
		{
			name: "inline prose mention at very end of reply",
			full: "工具调用使用标记 ```tool_call",
		},
	}

	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			final, calls, why := parseToolCallsDiag(c.full)
			if len(calls) != 0 || why != "" || final != strings.TrimSpace(c.full) {
				t.Fatalf("parseToolCallsDiag swallowed prose: calls=%d why=%q final=%q want=%q", len(calls), why, final, strings.TrimSpace(c.full))
			}
			for _, chunks := range [][]string{
				{c.full},
				chars(c.full),
				// Split right after the first backtick of a 4-backtick run if present.
				{c.full[:len(c.full)/2], c.full[len(c.full)/2:]},
			} {
				streamed := feed(t, chunks)
				combined := streamed + remainingOf(final, streamed)
				if strings.TrimSpace(combined) != final {
					t.Fatalf("streamed+remaining mismatch: streamed=%q combined=%q want=%q", streamed, combined, final)
				}
			}
		})
	}

	t.Run("inline prose mention followed by real tool_call block still parses real call", func(t *testing.T) {
		full := "说明：通过 ````tool_call```` 调用宿主工具。\n```tool_call\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.txt\"}}\n```\n完成。"
		streamed := feed(t, chars(full))
		final, calls := parseToolCalls(full)
		if len(calls) != 1 || calls[0].Function.Name != "read_file" {
			t.Fatalf("expected 1 real tool call, got %+v", calls)
		}
		want := "说明：通过 ````tool_call```` 调用宿主工具。\n\n完成。"
		if final != want {
			t.Fatalf("final=%q want=%q", final, want)
		}
		if strings.TrimSpace(streamed+remainingOf(final, streamed)) != want {
			t.Fatalf("streamed mismatch: %q", streamed)
		}
	})

	t.Run("unparseable tool_call example does not swallow later code block sections", func(t *testing.T) {
		for _, tc := range []struct {
			name string
			full string
			want string
		}{
			{
				name: "standalone 3-backtick close",
				full: "1. 示例：\n```tool_call\n{\"name\": \"func_name\", \"arguments\": {...}}\n```\n\n2. 其它规则：\n```bash\necho hi\n```\n结束。",
				want: "1. 示例：\n\n\n2. 其它规则：\n```bash\necho hi\n```\n结束。",
			},
			{
				name: "4-backtick close",
				full: "1. 示例：\n```tool_call\n{\"name\": bad}\n````\n\n2. 其它规则：\n```bash\necho hi\n```\n结束。",
				want: "1. 示例：\n\n\n2. 其它规则：\n```bash\necho hi\n```\n结束。",
			},
			{
				name: "same-line EOL close",
				full: "1. 示例：\n```tool_call\n{\"name\": bad} trailing```\n\n2. 其它规则：\n```bash\necho hi\n```\n结束。",
				want: "1. 示例：\n\n\n2. 其它规则：\n```bash\necho hi\n```\n结束。",
			},
			{
				name: "unbalanced inner language tag inside broken JSON",
				full: "1. 示例：\n```tool_call\n{\"name\": bad, \"msg\": \"Use ```bash for shell\"}\n```\n\n2. 其它规则：\n```bash\necho hi\n```\n结束。",
				want: "1. 示例：\n\n\n2. 其它规则：\n```bash\necho hi\n```\n结束。",
			},
		} {
			t.Run(tc.name, func(t *testing.T) {
				final, calls, why := parseToolCallsDiag(tc.full)
				if len(calls) != 0 || why == "" {
					t.Fatalf("expected unparseable example dropped with reason, got calls=%d why=%q", len(calls), why)
				}
				if final != tc.want {
					t.Fatalf("later section was swallowed: got=%q want=%q", final, tc.want)
				}
			})
		}
	})
}

func TestRemainingOfHandlesTrimmedWhitespace(t *testing.T) {
	if got := remainingOf("", "\n"); got != "" {
		t.Fatalf("leading newline before pure tool_call should yield empty, got %q", got)
	}
	if got := remainingOf("开始了。", "开始了。\n"); got != "" {
		t.Fatalf("trailing newline before fence should yield empty, got %q", got)
	}
	if got := remainingOf("...", "\n\n...\n"); got != "" {
		t.Fatalf("surrounding whitespace trimmed by parseToolCalls should yield empty, got %q", got)
	}
	if got := remainingOf("你好世界", "\n你好"); got != "世界" {
		t.Fatalf("leading whitespace trimmed must still flush unsent tail, got %q", got)
	}
	if got := remainingOf("Checking...\nDone!", "Checking...\n\n"); got != "Done!" {
		t.Fatalf("trailing whitespace shrinkage must flush remaining tail, got %q", got)
	}
	if got := remainingOf("Checking...\nhttps://example.com", "Checking... "); got != "\nhttps://example.com" {
		t.Fatalf("trailing space before held URL must flush remaining tail, got %q", got)
	}
	if got := remainingOf("参考 [文档](https://a.b/x) 并继续阅读后面的详细说明内容。接下来继续", "参考 https://a.b/x 并继续阅读后面的详细说明内容\u3000"); got != "。接下来继续" {
		t.Fatalf("multi-byte Unicode space vs CJK punctuation must not split UTF-8 rune, got %q", got)
	}
	if got := remainingOf("abcxyz", "abcdef"); got != "" {
		t.Fatalf("true divergence must still abort tail flush, got %q", got)
	}
}

func TestToolFenceGateAndParserCutFabricatedPostToolTurn(t *testing.T) {
	t.Run("parallel tool_calls followed by hallucinated Tool result, system message, CoT, and fake report", func(t *testing.T) {
		full := "```tool_call\n{\"name\":\"run_command\",\"arguments\":{\"CommandLine\":\"ls\"}}\n```\n\n" +
			"```tool_call\n{\"name\":\"run_command\",\"arguments\":{\"CommandLine\":\"pwd\"}}\n```\n\n" +
			"[Tool result for run_command]: ✅ 命令成功（exit 0）。输出：\nCommand exited with code 0.\n\n" +
			"[Message] timestamp=2026-12-12T09:44:54Z sender=system\n</SYSTEM_MESSAGE>\n\n" +
			"OH!! LOOK AT file_operations.py!!\n核实结果：这是基于伪造结果的假报告。"

		final, calls, dropped, fabricated := parseToolCallsFull(full)
		if !fabricated || dropped != "" {
			t.Fatalf("expected fabricated=true dropped='', got fabricated=%v dropped=%q", fabricated, dropped)
		}
		if final != "" {
			t.Fatalf("expected empty clean text after cutting fabricated turn, got %q", final)
		}
		if len(calls) != 2 || calls[0].Function.Name != "run_command" || calls[1].Function.Name != "run_command" {
			t.Fatalf("expected 2 real tool calls, got %+v", calls)
		}

		for _, tc := range []struct {
			name   string
			chunks []string
		}{
			{"whole", []string{full}},
			{"byte-by-byte", chars(full)},
			{"split-across-marker", []string{full[:130], full[130:136], full[136:145], full[145:]}},
		} {
			var out strings.Builder
			g := newToolFenceGate(func(s string) { out.WriteString(s) })
			for _, ch := range tc.chunks {
				g.Push(ch)
			}
			if !g.Truncated() {
				t.Fatalf("%s: expected gate.Truncated()=true", tc.name)
			}
			got := out.String()
			if strings.Contains(got, "Tool result") || strings.Contains(got, "OH!!") || strings.Contains(got, "核实结果") {
				t.Fatalf("%s: fabricated continuation leaked to client: %q", tc.name, got)
			}
			if strings.TrimSpace(got+remainingOf(final, got)) != final {
				t.Fatalf("%s: streamed+remaining mismatch: streamed=%q final=%q", tc.name, got, final)
			}
		}
	})

	t.Run("drops hallucinated turn-2 tool_call after fabricated Tool result while preserving pre-tool prose", func(t *testing.T) {
		full := "正在排查日志。\n```tool_call\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.go\"}}\n```\n" +
			"[Tool result for read_file]: fake output\n" +
			"```tool_call\n{\"name\":\"run_command\",\"arguments\":{\"CommandLine\":\"rm -rf /tmp/fake\"}}\n```"

		final, calls, _, fabricated := parseToolCallsFull(full)
		if !fabricated {
			t.Fatal("expected fabricated=true")
		}
		if final != "正在排查日志。" {
			t.Fatalf("pre-tool prose mismatch: got %q", final)
		}
		if len(calls) != 1 || calls[0].Function.Name != "read_file" {
			t.Fatalf("must only keep pre-fabrication tool_call, got %+v", calls)
		}
		var out strings.Builder
		g := newToolFenceGate(func(s string) { out.WriteString(s) })
		for _, ch := range chars(full) {
			g.Push(ch)
		}
		if !g.Truncated() {
			t.Fatal("expected gate.Truncated()=true")
		}
		if strings.TrimSpace(out.String()+remainingOf(final, out.String())) != final {
			t.Fatalf("stream mismatch: out=%q final=%q", out.String(), final)
		}
	})

	t.Run("normal reply without tool_call mentioning [Tool result and <SYSTEM_MESSAGE> is untouched", func(t *testing.T) {
		full := "排查结论：\n[Tool result for run_command]: 这是文档中引用的日志格式。\n<SYSTEM_MESSAGE>\n正常正文继续。"
		final, calls, _, fabricated := parseToolCallsFull(full)
		if fabricated || len(calls) != 0 || final != full {
			t.Fatalf("normal reply must not be truncated: fab=%v calls=%d final=%q", fabricated, len(calls), final)
		}
		var out strings.Builder
		g := newToolFenceGate(func(s string) { out.WriteString(s) })
		for _, ch := range chars(full) {
			g.Push(ch)
		}
		if g.Truncated() || out.String() != full {
			t.Fatalf("normal reply stream was altered: truncated=%v out=%q", g.Truncated(), out.String())
		}
	})

	t.Run("legitimate post-tool bracket prose and immediate no-newline fabricated marker", func(t *testing.T) {
		legit := "before\n```tool_call\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.go\"}}\n```\n[note] checking done."
		final, calls, _, fabricated := parseToolCallsFull(legit)
		if fabricated || len(calls) != 1 || final != "before\n\n[note] checking done." {
			t.Fatalf("legitimate [note] after tool_call should pass: fab=%v calls=%d final=%q", fabricated, len(calls), final)
		}
		var out strings.Builder
		g := newToolFenceGate(func(s string) { out.WriteString(s) })
		for _, ch := range chars(legit) {
			g.Push(ch)
		}
		if g.Truncated() || strings.TrimSpace(out.String()+remainingOf(final, out.String())) != final {
			t.Fatalf("legitimate [note] stream failed: truncated=%v out=%q", g.Truncated(), out.String())
		}

		noNL := "```tool_call\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.go\"}}\n```\\[Tool result for read_file]: fake"
		final2, calls2, _, fabricated2 := parseToolCallsFull(noNL)
		if !fabricated2 || len(calls2) != 1 || final2 != "" {
			t.Fatalf("no-newline escaped fabricated marker must be cut: fab=%v calls=%d final=%q", fabricated2, len(calls2), final2)
		}
		var out2 strings.Builder
		g2 := newToolFenceGate(func(s string) { out2.WriteString(s) })
		for _, ch := range chars(noNL) {
			g2.Push(ch)
		}
		if !g2.Truncated() || out2.String() != "" {
			t.Fatalf("no-newline escaped marker leaked: truncated=%v out=%q", g2.Truncated(), out2.String())
		}
	})

	t.Run("cuts fabricated <ToolOutput> and <<<TOOL>>> markers after valid tool_call", func(t *testing.T) {
		for _, sample := range []string{
			"```tool_call\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.go\"}}\n```\n\n<ToolOutput tool=\"read_file\">fake</ToolOutput>\nfake answer",
			"```tool_call\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.go\"}}\n```\n<<<TOOL read_file>>>\nfake",
		} {
			final, calls, _, fabricated := parseToolCallsFull(sample)
			if !fabricated || len(calls) != 1 || final != "" {
				t.Fatalf("expected fabricated cut for %q: fab=%v calls=%d final=%q", sample, fabricated, len(calls), final)
			}
			var out strings.Builder
			g := newToolFenceGate(func(s string) { out.WriteString(s) })
			for _, ch := range chars(sample) {
				g.Push(ch)
			}
			if !g.Truncated() || out.String() != "" {
				t.Fatalf("stream gate must cut %q without leaking: truncated=%v out=%q", sample, g.Truncated(), out.String())
			}
		}
	})
}
