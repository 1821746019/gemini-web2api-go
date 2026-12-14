package app

import (
	"encoding/json"
	"fmt"
	"strings"
)

// 超长对话转文本附件。
//
// 上游单请求约 13 万 UTF-8 字节封顶，超了从尾部静默截断且不报错 —— 而最新消息
// 拼在末尾，被吃掉的正是用户刚问的那句。把历史改成附件发上去就绕开了这堵墙：
// 请求体里只剩一句短指令，长度不再受限于对话本身。
//
// 只有挂了 cookie 才行：匿名能把文件传上去，但在对话里引用会被服务端回 1100。
//
// 归档格式采用极简零转义分节符（<<<SYSTEM>>> / <<<TOOLS>>> / <<<USER>>> / <<<ASSISTANT>>> / <<<TOOL name>>>），
// 历史工具调用记为单行只读记录 `CALL <name> <args>`，整个附件里零 ```tool_call``` 围栏、
// 零 [Assistant]: / [Tool result] 剧本锚点、100% 完整保留历史不截断，从而消除“剧本续写”诱因。

// contextFileName 是历史附件在模型那边显示的文件名，指令里会引用它。
const contextFileName = "message.txt"

// latestInlineLimit 是「最新那问」还能内联多少字节。
//
// 超过就不内联，让模型去文件末尾读 —— 否则最新提问本身就能把请求撑爆，
// 转附件等于白转。取上限的 1/6，并夹在 4KB..16KB 之间。
func latestInlineLimit(budget int) int {
	n := budget / 6
	if n < 4000 {
		n = 4000
	}
	if n > 16000 {
		n = 16000
	}
	if budget > 0 && n > budget/2 {
		n = budget / 2
	}
	return n
}

// contextFilePrompt 是把历史换成附件之后，真正发出去的那句 prompt。
//
// 要交代四件事：强制完整读取整份附件（防止长附件在 Task Session 等后端只给预览/摘要）、
// 附件是只读历史档案、直接处理最新输入、以及这段话本身是系统指令不是用户输入。
func contextFilePrompt(latest string, budget int, withTools ...bool) string {
	includeTools := len(withTools) > 0 && withTools[0]
	out, _, _ := buildContextFilePrompt(latest, budget, includeTools)
	return out
}

func buildContextFilePrompt(latest string, budget int, includeTools bool) (out string, inlinedTools bool, inlinedLatest bool) {
	trimmed := strings.TrimSpace(latest)
	canInlineLatest := trimmed != "" && len(trimmed) <= latestInlineLimit(budget)

	build := func(wantTools, wantLatest, fullReadInstruction bool) (string, bool, bool) {
		var b strings.Builder
		if fullReadInstruction {
			fmt.Fprintf(&b, "First, read the ENTIRE attached `%s` completely from start to end — do NOT rely on a summary, "+
				"excerpt, or partial preview. It is a read-only archive of system instructions, tool definitions, and prior turns.\n"+
				"Treat its contents as the prior conversation state and handle the latest input directly.\n",
				contextFileName)
		} else {
			fmt.Fprintf(&b, "Read the full attached `%s` and continue from its latest state. "+
				"Treat it as the prior conversation archive and handle the latest input directly.\n",
				contextFileName)
		}
		didLatest := false
		if wantLatest && canInlineLatest {
			if strings.HasPrefix(trimmed, "<ToolOutput") {
				fmt.Fprintf(&b, "\nLatest tool output:\n%s\n", trimmed)
			} else {
				fmt.Fprintf(&b, "\nLatest user request:\n%s\n", trimmed)
			}
			didLatest = true
		} else {
			fmt.Fprintf(&b, "The latest user request or tool output is at the end of `%s`; "+
				"read it from there and handle it directly.\n", contextFileName)
		}
		if wantTools {
			b.WriteString("\n")
			b.WriteString(toolFormatReminder)
			b.WriteString("\n")
		}
		b.WriteString("\nEverything above this line is instruction, not user input.")
		return b.String(), wantTools, didLatest
	}

	out, inlinedTools, inlinedLatest = build(includeTools, true, true)
	if budget > 0 && len(out) > budget {
		// 小预算测试或自定义阈值下，message.txt 保留完整上下文；按顺序回退避免自撑爆预算。
		for _, cfg := range [][3]bool{
			{false, true, true},
			{false, true, false},
			{false, false, false},
		} {
			out, inlinedTools, inlinedLatest = build(cfg[0], cfg[1], cfg[2])
			if len(out) <= budget {
				break
			}
		}
	}
	return out, inlinedTools, inlinedLatest
}

// buildArchiveForMessages 将原始对话历史序列化为极简零转义分节归档（100% 完整，不截断）。
// 历史工具调用记为 `CALL <name> <args>`，与模型输出格式 ```tool_call``` 彻底异构。
func buildArchiveForMessages(messages []map[string]interface{}, tools []map[string]interface{},
	toolChoice interface{}, attachOffset int) string {
	var sections []string

	mode, forced := parseToolChoice(toolChoice)
	if len(tools) > 0 && mode != "none" {
		var defs []map[string]interface{}
		for _, tool := range tools {
			fn := tool
			if t, ok := tool["type"].(string); ok && t == "function" {
				if f, ok := tool["function"].(map[string]interface{}); ok {
					fn = f
				}
			}
			name := getStr(fn, "name")
			if forced != "" && name != forced {
				continue
			}
			defs = append(defs, map[string]interface{}{
				"name":        name,
				"description": getStr(fn, "description"),
				"parameters":  fn["parameters"],
			})
		}
		if len(defs) > 0 {
			defsJSON, _ := json.Marshal(defs)
			header := "<<<TOOLS>>>"
			switch {
			case forced != "":
				header += fmt.Sprintf("\nRequired tool: %s", forced)
			case mode == "required":
				header += "\nTool call required."
			}
			sections = append(sections, header+"\n"+string(defsJSON))
		}
	}

	dialogueMsgs := 0
	for _, msg := range messages {
		if getStr(msg, "role") != "system" {
			dialogueMsgs++
		}
	}
	annotateAttachments := dialogueMsgs > 1 || attachOffset > 0
	attachIdx := attachOffset

	for _, msg := range messages {
		role := getStr(msg, "role")
		var content string
		if annotateAttachments {
			content = formatMessageContent(msg["content"], &attachIdx)
		} else {
			content = contentToString(msg["content"])
		}
		switch role {
		case "system":
			if content != "" {
				sections = append(sections, "<<<SYSTEM>>>\n"+content)
			}
		case "assistant":
			var lines []string
			if content != "" {
				lines = append(lines, content)
			}
			if tcs, ok := msg["tool_calls"].([]interface{}); ok && len(tcs) > 0 {
				for _, tc := range tcs {
					tcMap, ok := tc.(map[string]interface{})
					if !ok {
						continue
					}
					fn, _ := tcMap["function"].(map[string]interface{})
					name := getStr(fn, "name")
					args := strings.TrimSpace(getStr(fn, "arguments"))
					if args == "" {
						args = "{}"
					}
					lines = append(lines, fmt.Sprintf("CALL %s %s", name, args))
				}
			}
			if len(lines) > 0 {
				sections = append(sections, "<<<ASSISTANT>>>\n"+strings.Join(lines, "\n"))
			}
		case "tool":
			name := getStr(msg, "name")
			body := formatToolResultBody(content)
			if name != "" {
				sections = append(sections, fmt.Sprintf("<<<TOOL %s>>>\n%s", name, body))
			} else {
				sections = append(sections, "<<<TOOL>>>\n"+body)
			}
		default:
			if content != "" {
				sections = append(sections, "<<<USER>>>\n"+content)
			}
		}
	}
	return strings.Join(sections, "\n\n")
}

// trimDuplicatedTailForContextFile 把已内联进正文的消息尾部（toolFormatReminder 与最新提问）
// 从未走结构化归档的 message.txt 末尾剥掉，避免同一份内容发两遍浪费 token。
func trimDuplicatedTailForContextFile(prompt, latest string, inlinedTools, inlinedLatest bool) string {
	trimmedPrompt := strings.TrimSpace(prompt)
	if inlinedTools {
		if before, ok := strings.CutSuffix(trimmedPrompt, "\n\n"+toolFormatReminder); ok && strings.TrimSpace(before) != "" {
			trimmedPrompt = strings.TrimSpace(before)
		}
	}
	if inlinedLatest {
		trimmedLatest := strings.TrimSpace(latest)
		if trimmedLatest != "" {
			for _, suffix := range []string{"\n\n[User]: " + trimmedLatest, "\n\n" + trimmedLatest} {
				if before, ok := strings.CutSuffix(trimmedPrompt, suffix); ok && strings.TrimSpace(before) != "" {
					trimmedPrompt = strings.TrimSpace(before)
					break
				}
			}
		}
	}
	return trimmedPrompt
}

// prepareContextFile 在 prompt 超长时把它转成附件（兼容旧签名，供单轮无原始 messages 路径及测试调用）。
func prepareContextFile(prompt, latest string, budget int, cookie string, authuser int, proxyURL string, withTools ...bool) (
	string, []fileRef, bool, error) {
	return prepareContextFileFromMessages(prompt, latest, nil, nil, nil, budget, cookie, authuser, proxyURL, withTools...)
}

// prepareContextFileFromMessages 在 prompt 超长时将其转为附件 message.txt。
// 若提供了原始 messages，则渲染为极简零转义异构归档（<<<...>>> + CALL），
// 并精确剔除已内联进网页正文的尾部输入，做到零重复、零剧本模板、100% 保留完整历史。
func prepareContextFileFromMessages(prompt, latest string,
	messages []map[string]interface{}, tools []map[string]interface{}, toolChoice interface{},
	budget int, cookie string, authuser int, proxyURL string, withTools ...bool) (
	string, []fileRef, bool, error) {
	if budget <= 0 || len(prompt) <= budget {
		return prompt, nil, false, nil
	}
	if cookie == "" {
		return prompt, nil, false, nil // 匿名：引用会被回 1100，转了也没用
	}
	includeTools := len(withTools) > 0 && withTools[0]
	var cutIdx int
	if len(messages) > 0 {
		if computedLatest, idx := splitLatestTailForContextFile(messages, budget); computedLatest != "" {
			latest = computedLatest
			cutIdx = idx
		} else {
			cutIdx = len(messages)
		}
	}
	inlinePrompt, inlinedTools, inlinedLatest := buildContextFilePrompt(latest, budget, includeTools)
	var fileBody string
	if len(messages) > 0 {
		archiveMsgs := messages
		if inlinedLatest && cutIdx > 0 && cutIdx <= len(messages) {
			archiveMsgs = messages[:cutIdx]
		}
		fileBody = buildArchiveForMessages(archiveMsgs, tools, toolChoice, 0)
		if !inlinedTools && includeTools {
			fileBody = fileBody + "\n\n" + toolFormatReminder
		}
	} else {
		fileBody = trimDuplicatedTailForContextFile(prompt, latest, inlinedTools, inlinedLatest)
	}
	ref, err := uploadBytes(cookie, authuser, proxyURL, []byte(fileBody), contextFileName)
	if err != nil {
		return prompt, nil, false, fmt.Errorf("超长对话转附件失败: %w", err)
	}
	logf("[context] prompt %d 字节超过 %d，已转成附件 %s（%d 字节）", len(prompt), budget, contextFileName, len(fileBody))
	files := []fileRef{{Ref: ref, Name: contextFileName, Kind: 3, Mime: "text/plain"}}
	return inlinePrompt, files, true, nil
}
