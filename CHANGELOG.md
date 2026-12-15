# Changelog

All notable changes to Blackbox Build are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

**What's New popup:** each bullet's **first sentence** is what users see. Keep it to one short line (at most 90 characters; added / fixed / improved, no paths, no implementation details). One more short sentence is allowed here only. Every `### Added` / `### Changed` / `### Fixed` block is followed by its `**中文 · 新增**` / `**中文 · 变更**` / `**中文 · 修复**` block with the same number of bullets. Do **not** rewrite a released `## [X.Y.Z]` section. Bump `package.json`, `src-tauri/Cargo.toml` and `src-tauri/tauri.conf.json` together; installers are built locally (see `docs/BUILD.md`).

## [Unreleased]

### Fixed
- Files with Windows (CRLF) line endings no longer look edited the moment they open. Saving keeps their line endings.
- The Coding Agent's multi-file edits now match and keep CRLF line endings and the BOM.
- The logic planner and its rules now work with non-ASCII text on every system.
- Memory stays intact when the app and the Coding Agent write it at the same time. A damaged memory file is set aside and the last good copy restored.
- A vector cache write cut short by a crash no longer breaks the cache.

**中文 · 修复**
- 使用 Windows（CRLF）换行的文件打开后不再显示为已修改。保存时保留原有换行符。
- 编程助手的多文件编辑现在能匹配并保留 CRLF 换行符和 BOM。
- 逻辑规划器及其规则现在在任何系统上都能处理非 ASCII 文本。
- 应用和编程助手同时写入记忆时，记忆保持完整。损坏的记忆文件会被移到一旁，并恢复最近一次完好的副本。
- 崩溃中断的向量缓存写入不再损坏缓存。

## [0.3.0] - 2026-10-28

> **Highlight:** The Coding Agent now builds, tests, refactors and packages your apps.
>
> **中文 · 亮点：** 编程助手现在可以构建、测试、重构并打包你的应用。

### Added
- The Coding Agent runs your project's build, test and lint tasks. Their errors appear by file and line in Problems and in the agent's next turn.
- The Coding Agent can run commands and keep dev servers and builds going in the background. It answers simple prompts but never types a password or key.
- The Coding Agent finds every usage of a symbol and renames it safely across the workspace. TypeScript renames go through the project's own language service.
- The Coding Agent can search your code by meaning with the Coding Embed model. Without one it still searches by words and the call graph.
- The Coding Agent can turn a web app into a desktop app and build its installers. On Windows that is an NSIS setup and an MSI, made with Tauri.
- Failed builds and tests are remembered, so the agent recognises a similar failure later.

**中文 · 新增**
- 编程助手可以运行项目自己的构建、测试和代码检查任务。错误按文件和行号显示在「问题」列表和助手的下一轮里。
- 编程助手可以运行命令，并让开发服务器和构建在后台继续运行。它能回答简单的提示，但从不输入密码或密钥。
- 编程助手可以找出一个符号的所有用法，并在整个工作区安全地重命名。TypeScript 的重命名使用项目自己的语言服务。
- 编程助手可以用 Coding Embed 模型按含义搜索代码。没有模型时仍可按词语和调用图搜索。
- 编程助手可以把网页应用变成桌面应用并生成安装包。在 Windows 上用 Tauri 生成 NSIS 安装程序和 MSI。
- 失败的构建和测试会被记住，之后遇到类似的失败时助手能认出来。

### Changed
- Blackbox Build now has its own app id, data folder, links and skin packs. Settings, chats, memory and the Coding Agent setup move over on first launch.
- There is no in-app updater or remote release channel anymore. You build installers on your own PC.
- The Coding Agent's tools use the same embedding model as the app. Its API key stays in the app's secret store.

**中文 · 变更**
- Blackbox Build 现在有自己的应用 ID、数据目录、链接和皮肤包。设置、对话、记忆和编程助手的配置会在首次启动时自动迁移。
- 不再有应用内更新器和远程发布渠道。安装包在你自己的电脑上构建。
- 编程助手的工具与应用使用同一个嵌入模型。它的 API 密钥保存在应用的密钥存储中。

### Fixed
- Session dates in the sidebar stay right across daylight-saving changes.
- Daily cost totals no longer move to the previous day in time zones west of UTC.

**中文 · 修复**
- 侧边栏的会话日期在夏令时切换前后保持正确。
- 在 UTC 以西的时区，每日费用统计不再错算到前一天。

Blackbox Build 0.3.0 is the first release under its own name. It grew from an MIT-licensed open-source desktop app for the Grok Build CLI (see `LICENSE`); changes made before 0.3.0 are not listed here.
