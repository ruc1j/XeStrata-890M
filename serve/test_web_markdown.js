// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// The chat's Markdown (inline and blocks in serve/web/app.js), run in Node with a plain codeBlock.
//   node serve/test_web_markdown.js      (serve/test_web_markdown.py runs it too and skips when node is missing)
/* global require, __dirname */   // Node
"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const app = fs.readFileSync(path.join(__dirname, "web", "app.js"), "utf8");
const part = (from, to) => {
  const a = app.indexOf(from), b = app.indexOf(to, a);
  assert.ok(a >= 0 && b > a, `app.js: ${from}`);
  return app.slice(a, b);
};
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const codeBlock = (lang, code, complete) => `<pre data-lang="${lang}"${complete ? "" : " data-open"}>${esc(code)}</pre>`;
const markdown = new Function("esc", "codeBlock",
  part("function inline(", "// An ```svg") + part("function blocks(", "// ------------------------------------------------------------------ Chat\n") +
  "return markdown;")(esc, codeBlock);

const decodeText = new Function(part("function decodeText(", "function isTextFile(") + "return decodeText;")();

const cases = {
  code_under_a_list_item_keeps_its_lines() {
    assert.equal(markdown("- run:\n  ```python\n  for i in x:\n      print(i)\n  ```"),
                 '<ul><li>run:<pre data-lang="python">for i in x:\n    print(i)</pre></li></ul>');
    assert.equal(markdown("1. a\n\n   ```bash\n   ls\n\n   cd\n   ```\n\n2. b"),
                 '<ol><li>a<pre data-lang="bash">ls\n\ncd</pre></li><li>b</li></ol>');
  },
  lists() {
    assert.equal(markdown("1. one\n\n2. two\n\n3. three"), "<ol><li>one</li><li>two</li><li>three</li></ol>");
    assert.equal(markdown("3. x\n4. y"), '<ol start="3"><li>x</li><li>y</li></ol>');
    assert.equal(markdown("- a\n  - b\n    - c\n- d"), "<ul><li>a<ul><li>b<ul><li>c</li></ul></li></ul></li><li>d</li></ul>");
    assert.equal(markdown("- a\n1. b"), "<ul><li>a</li></ul><ol><li>b</li></ol>");
    assert.equal(markdown("- a\n\ntext"), "<ul><li>a</li></ul><p>text</p>");
    assert.equal(markdown("- a\n\n---\n- b"), "<ul><li>a</li></ul><hr><ul><li>b</li></ul>");
  },
  fences() {
    assert.equal(markdown("~~~js\na\n~~~"), '<pre data-lang="js">a</pre>');
    assert.equal(markdown("````md\n```\nx\n```\n````\nend"), '<pre data-lang="md">```\nx\n```</pre><p>end</p>');
    assert.equal(markdown("a\n```py\nx = 1"), '<p>a</p><pre data-lang="py" data-open>x = 1</pre>', "still being written");
    assert.equal(markdown("- a:\n  ```html\n  <b>"), '<ul><li>a:<pre data-lang="html" data-open>&lt;b&gt;</pre></li></ul>');
    assert.equal(markdown("```\r\na\r\n```"), '<pre data-lang="">a</pre>');
  },
  text() {
    assert.equal(markdown("a **b** *c* `d*e*` ~~f~~\ng"),
                 '<p>a <strong>b</strong> <em>c</em> <code class="inline">d*e*</code> <del>f</del><br>g</p>');
    assert.equal(markdown("snake_case_name and 2 * 3 * 4"), "<p>snake_case_name and 2 * 3 * 4</p>");
    assert.equal(markdown("[x](https://e.org/a_(b))"), '<p><a href="https://e.org/a_(b)" target="_blank" rel="noopener noreferrer">x</a></p>');
    assert.equal(markdown("[x](javascript:alert(1)) <img src=x>"), "<p>[x](javascript:alert(1)) &lt;img src=x&gt;</p>");
    assert.equal(markdown("# T #\n> q\n> - r"), "<h3>T</h3><blockquote><p>q</p><ul><li>r</li></ul></blockquote>");
    assert.equal(markdown("\0" + "0\0 `a`"), '<p>\uFFFD0\uFFFD <code class="inline">a</code></p>', "no forged slot");
  },
  tables() {
    assert.equal(markdown("| a | b |\n|---|--:|\n| 1 | `x` |\nend"),
                 '<table><thead><tr><th>a</th><th style="text-align:right">b</th></tr></thead><tbody>' +
                 '<tr><td>1</td><td style="text-align:right"><code class="inline">x</code></td></tr></tbody></table><p>end</p>');
    assert.equal(markdown("a | b\nc"), "<p>a | b<br>c</p>");
  },
  encodings_of_an_attached_file() {
    const read = (...hex) => decodeText(Uint8Array.from(hex.join(" ").split(" ").map((x) => parseInt(x, 16))).buffer);
    assert.deepEqual(read("e6 97 a5 e6 9c ac"), {text: "日本", encoding: ""});
    assert.deepEqual(read("ef bb bf 61"), {text: "a", encoding: ""}, "the BOM is no text");
    assert.deepEqual(read("93 fa 96 7b"), {text: "日本", encoding: "Shift_JIS"});
    assert.deepEqual(read("83 65 83 58 83 67"), {text: "テスト", encoding: "Shift_JIS"});
    assert.deepEqual(read("c6 fc cb dc"), {text: "日本", encoding: "EUC-JP"});
    assert.deepEqual(read("a5 c6 a5 b9 a5 c8"), {text: "テスト", encoding: "EUC-JP"});
    assert.deepEqual(read("ff fe e5 65"), {text: "日", encoding: "UTF-16"});
    assert.deepEqual(read("fe ff 65 e5"), {text: "日", encoding: "UTF-16"});
    assert.equal(read("63 61 66 e9 20"), null, "Latin-1");
    assert.deepEqual(decodeText(new ArrayBuffer(0)), {text: "", encoding: ""});
  },
  a_long_or_deep_reply_is_drawn_quickly() {
    const t0 = Date.now();
    markdown(Array.from({length: 400}, (_, i) => `${" ".repeat(i)}- x`).join("\n"));
    markdown("- item\n\n".repeat(4000));
    markdown(`${"*a ".repeat(3000)}\n${"`".repeat(3000)}\n${"[".repeat(3000)}`);
    assert.ok(Date.now() - t0 < 3000, `${Date.now() - t0} ms`);
  },
};
for (const [name, run] of Object.entries(cases)) { run(); console.log(`ok ${name}`); }
