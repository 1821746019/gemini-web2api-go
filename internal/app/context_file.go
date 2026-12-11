package app

import (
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
// **附件不是无限的：模型实际能看到的内容合计约 16 万字节。** 判据是总量固定
// 260,417 字节、只挪暗号的绝对偏移 —— 121,836 处读得到、157,833 处读得到（3/3）、
// 163,371 处读不到（0/3）。
//
// 这是**总预算**，不是每份附件各有额度：切成 7 份 10KB 的小文件后，第 3 份和第 5 份
// 里的内容照样读得到，说明后面的附件确实被读；但把 260KB 切成 2 份 150KB，第 2 份里
// 偏移 182K 处的内容仍然读不到。所以切分不解决问题，只是多传几次，已撤掉。
//
// 排除过的解释：不是异步摄取没跟上（上传后等 10 秒再引用，结果一样）；不是提问方式
// 太弱（换三种指令，包括明确要求"从头到尾完整读一遍"，同样读不到）。
//
// 所以附件把可用长度从 13 万提到约 16 万 —— 它拆掉的是**请求体大小**那堵墙，
// 紧接着就撞上**上下文总量**这堵墙。改善有限但真实，而且这段是我们可控的：
// 超了明确报错，不像内联那样被上游静默截断。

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
// 附件是当前对话状态、直接回答最新那问、以及这段话本身是系统指令不是用户输入。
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
				"excerpt, or partial preview. It contains the full system instructions, available tool definitions, and conversation history.\n"+
				"Treat its full contents as the current conversation state and answer the latest user request directly.\n",
				contextFileName)
		} else {
			fmt.Fprintf(&b, "Read the full attached `%s` and continue from its latest state. "+
				"Treat it as the current conversation and answer the latest user request directly.\n",
				contextFileName)
		}
		didLatest := false
		if wantLatest && canInlineLatest {
			fmt.Fprintf(&b, "\nLatest user request:\n%s\n", trimmed)
			didLatest = true
		} else {
			fmt.Fprintf(&b, "The latest user request is at the end of `%s`; "+
				"read it from there and answer it directly.\n", contextFileName)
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
		// 小预算测试或自定义阈值下，message.txt 末尾保留完整工具指令与最新请求；按顺序回退避免自撑爆预算。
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

// trimDuplicatedTailForContextFile 把已内联进正文的消息尾部（toolFormatReminder 与最新提问）
// 从上传的 message.txt 末尾剥掉，避免同一份内容发两遍浪费 token。
//
// 为什么不干脆全塞进 message.txt、而要保留「≤latestInlineLimit 内联到正文 + >上限留在文件末尾」两套切分：
//  1. 普通 Chat 后端读附件有 ~160KB 上限、Task Session 遇到大附件可能先看前段预览——最新提问和
//     toolFormatReminder 排在最末尾，全放进文件容易被截断或漏读，导致答非所问或退化成代码块；
//  2. 若最新提问本身超过 latestInlineLimit（如粘贴大段日志），硬塞正文会再次撞上单请求字节墙，
//     此时只能留在 message.txt 末尾。
// 因此按是否内联精确切分：既保证零重复，又让绝大多数日常提问与工具格式指令 100% 必达正文。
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

// prepareContextFile 在 prompt 超长时把它转成附件。
//
// 返回 (要发的 prompt, 附件, 是否转了)。没超长、没 cookie、上传失败时都返回
// used=false，调用方照旧走内联那条路（然后会撞上超长检查报 400）。
//
// 上传失败**不静默回退到超长内联**：那样上游会把最新提问截掉，客户端拿到一个
// 答非所问的 200 却看不出问题。
func prepareContextFile(prompt, latest string, budget int, cookie string, authuser int, proxyURL string, withTools ...bool) (
	string, []fileRef, bool, error) {
	if budget <= 0 || len(prompt) <= budget {
		return prompt, nil, false, nil
	}
	if cookie == "" {
		return prompt, nil, false, nil // 匿名：引用会被回 1100，转了也没用
	}
	includeTools := len(withTools) > 0 && withTools[0]
	inlinePrompt, inlinedTools, inlinedLatest := buildContextFilePrompt(latest, budget, includeTools)
	fileBody := trimDuplicatedTailForContextFile(prompt, latest, inlinedTools, inlinedLatest)
	ref, err := uploadBytes(cookie, authuser, proxyURL, []byte(fileBody), contextFileName)
	if err != nil {
		return prompt, nil, false, fmt.Errorf("超长对话转附件失败: %w", err)
	}
	logf("[context] prompt %d 字节超过 %d，已转成附件 %s（%d 字节）", len(prompt), budget, contextFileName, len(fileBody))
	files := []fileRef{{Ref: ref, Name: contextFileName, Kind: 3, Mime: "text/plain"}}
	return inlinePrompt, files, true, nil
}
