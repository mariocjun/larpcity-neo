// Simplified Chinese presentation for the launcher.
// Translation happens only after the app has produced its View. IDs, option indexes,
// settings values, parsers and raw files remain in their original form.
// Setting catalogue attribution: LarpCity contributors, GPL-3.0-or-later,
// https://github.com/larpcity/larp/tree/main/locales (en.json / zh-CN.json).
// Setting translations are adapted from that catalogue. Launcher translations
// and matching logic are provided under the same licence.
#pragma once

#include <array>
#include <string>
#include <string_view>
#include "ui.h"

namespace larp::launcher::zh_cn {
struct Text { std::wstring_view en; std::wstring_view zh; };

inline constexpr Text kText[] = {
  {L"Render size while DLSS or FSR upscales, each side as a part of the output's.", L"DLSS 或 FSR 的内部渲染尺寸，各边按输出分辨率的一定比例计算。"},
  {L"Sharpening of the upscaled picture.", L"对超分辨率输出画面应用锐化。"},
  {L"Pictures generated between the title's frames: one, two or three to each.", L"在游戏原始帧之间插入一、二或三个生成帧。"},
  {L"What generates the pictures between the title's frames.", L"选择在游戏原始帧之间生成额外帧的技术。"},
  {L"The driver starts each frame's game tick as late as the card can take the frame.", L"让驱动在显卡准备好接收下一帧时才开始运算，以降低输入延迟。"},
  {L"Streamed textures one or two levels coarser than the title asks for.", L"将游戏请求的流式纹理细节降低一至两级。"},
  {L"Output size the title renders at: its window, its back buffers and the targets sized from the output.", L"游戏的输出分辨率，同时决定窗口、后台缓冲区及相关渲染目标的尺寸。"},
  {L"Frames a second the title aims for.", L"游戏的目标帧率。"},
  {L"What upscales the picture: NVIDIA DLSS or AMD FSR, in place of the title's own.", L"使用 NVIDIA DLSS 或 AMD FSR 取代游戏自带的超分辨率技术。"},
  {L"Render size while DLSS or FSR upscales, as a part of the output's.", L"DLSS 或 FSR 使用的内部渲染尺寸，占输出分辨率的一定比例。"},
  {L"Pictures generated between the title's frames: one or two to each.", L"在游戏原始帧之间生成一至两个额外帧。"},
  {L"The driver starts each frame's tick as late as possible. NVIDIA cards.", L"让驱动尽可能晚地开始每帧计算，以降低延迟；适用于 NVIDIA 显卡。"},
  {L"game folder", L"游戏所在磁盘"},
  {L"this run", L"本次运行"},
  {L"System check", L"系统检查"},
  {L"unknown", L"未知"},
  {L"unknown vendor", L"未知厂商"},
  {L"memory unknown", L"显存未知"},
  {L"yes", L"支持"},
  {L"no", L"不支持"},
  {L"none", L"无"},
  {L"on a hard disk", L"位于机械硬盘"},
  {L"on an SSD", L"位于 SSD"},
  {L"the title's own", L"游戏默认值"},
  {L"(not chosen)", L"（未自行指定）"},
  {L"a card without hardware ray tracing", L"显卡不支持硬件光线追踪"},
  {L"an RTX card: DLSS renders at a part of the output's size", L"RTX 显卡可通过 DLSS 降低内部渲染分辨率"},
  {L"FSR renders at a part of the output's size on every card", L"FSR 可在各类显卡上降低内部渲染分辨率"},
  {L"the render size players with such cards settle on", L"同类显卡常用的内部渲染尺寸"},
  {L"frame generation takes card memory this card does not have", L"帧生成需要额外显存，而该显卡显存不足"},
  {L"fewer ray-traced shadows", L"减少光线追踪阴影"},
  {L"smaller ray-tracing structures", L"减小光追加速结构"},
  {L"frame generation takes card memory: turn it off if the VRAM row of the panel (F9) is full", L"帧生成会占用显存；如果 F9 面板的 VRAM 已满，请关闭帧生成"},
  {L"start with series-s.cmd, not series-x.cmd", L"使用 series-s.cmd 启动"},
  {L"the smaller console's budgets take less of the card's memory", L"Series S 的预算更低，可减少显存占用"},
  {L"move the game and this folder to an SSD", L"将游戏和本目录移到 SSD"},
  {L"the game's folder is on a hard disk: streaming and the shader cache read all the time", L"游戏位于机械硬盘；流式载入及着色器缓存需要频繁读取"},
  {L"turn the page file on (system managed, on an SSD)", L"在 SSD 上启用由系统管理的页面文件"},
  {L"no page file: what does not fit the card and the memory ends the game", L"未启用页面文件，显存与内存不足时可能导致游戏退出"},
  {L"let the page file grow to 16 GB or more (system managed, on an SSD)", L"在 SSD 上启用系统管理的页面文件，使其可增长至至少 16 GB"},
  {L"plug the laptop in", L"连接笔记本电源"},
  {L"on battery the card and the processor run slower", L"使用电池时，显卡和处理器的性能会降低"},
  {L"raise the driver's shader cache: larp nv-profile --mb 1024 (a regular build's larp.exe)", L"增大驱动着色器缓存：larp nv-profile --mb 1024（使用常规版 larp.exe）"},
  {L"this card has no hardware ray tracing: the program is not made for it, and no setting repairs a picture with missing lighting", L"该显卡不支持硬件光线追踪，无法满足程序要求；更改设置也无法修复缺少光照的画面"},
  {L"hardware-accelerated GPU scheduling is off in Windows' graphics settings: the layer's two queues may not overlap without it", L"Windows 图形设置中的硬件加速 GPU 调度已关闭，兼容层的两个队列可能无法并行执行"},
  {L"less of the card's memory goes to the render targets", L"减少渲染目标的显存占用"},
  {L"the card fills at full detail", L"完整纹理细节会占满显存"},
  {L"Set the page file to 16 GB or more", L"将页面文件设置为至少 16 GB"},
  {L"the first start commits more than this PC's memory and page file hold", L"首次启动所需的提交内存超过本机内存与页面文件容量"},
  {L"Ray-traced shadows of moving objects", L"运动物体光追阴影"},
  {L"Whether moving objects cast ray-traced shadows.", L"是否为运动物体生成光追阴影。"},
  {L"Quality of the ray-traced shadows of the sun.", L"太阳光追阴影的质量。"},
  {L"Quality of the ray-traced shadows of local lights.", L"局部光源光追阴影的质量。"},
  {L"Your regular Larp folder (the one with bin\\larp.exe, cache and data in it)", L"选择常规版 Larp 目录（其中包含 bin\\larp.exe、cache 和 data）"},
  {L"Play", L"启动"},
  {L"This PC", L"本机配置"},
  {L"Settings", L"设置"},
  {L"Tools", L"工具"},
  {L"Updates", L"更新"},
  {L"Automatic input", L"自动识别输入"},
  {L"Gamepad", L"手柄"},
  {L"Keyboard + mouse", L"键盘与鼠标"},
  {L"Automatic", L"自动"},
  {L"The game is running", L"游戏正在运行"},
  {L"Ready to play", L"准备就绪"},
  {L"Not ready to play", L"尚未准备就绪"},
  {L"Running…", L"运行中…"},
  {L"Choose the game folder below first.", L"请先在下方选择游戏目录。"},
  {L"AMD build", L"AMD 版本"},
  {L"NVIDIA build", L"NVIDIA 版本"},
  {L"The game ended normally (exit code 0).", L"游戏已正常退出（退出代码 0）。"},
  {L"It left no crash file; see logs\\play.log.", L"未生成崩溃报告，请查看 logs\\play.log。"},
  {L"Open crash report", L"打开崩溃报告"},
  {L"Zipping…", L"正在打包…"},
  {L"Zip logs for a report", L"打包日志"},
  {L"Zip logs for a bug report", L"打包故障日志"},
  {L"Open logs folder", L"打开日志目录"},
  {L"Game folder", L"游戏目录"},
  {L"Folder", L"目录"},
  {L"Choose another game folder…", L"更换游戏目录…"},
  {L"Choose game folder…", L"选择游戏目录…"},
  {L"The system check: this PC suits the game's own mode", L"系统检查：本机适合默认画质"},
  {L"Nothing to change: the settings suit this PC.", L"当前设置适合本机，无需更改。"},
  {L"No system check yet", L"尚未进行系统检查"},
  {L"Open This PC", L"查看本机配置"},
  {L"Options", L"启动选项"},
  {L"Console the game sees", L"模拟主机"},
  {L"Series S renders less and is the one for cards with 6 to 12 GB of memory.", L"Series S 的渲染负载较低，适合显存为 6–12 GB 的显卡。"},
  {L"Automatic, as series-x.cmd and series-s.cmd: a connected pad is used, else keyboard and mouse.", L"与 series-x.cmd 和 series-s.cmd 一致：连接手柄时使用手柄，否则使用键盘与鼠标。"},
  {L"Pad only. The mouse pointer stays free.", L"仅使用手柄；鼠标指针保持自由。"},
  {L"Keyboard and mouse, with key caps as prompts, the direct mouse camera and keyboard driving. Your own keys: controls.ini in this folder.", L"使用键盘与鼠标，并显示键盘按键提示。鼠标控制视角，键盘控制驾驶；自定义按键位于本目录的 controls.ini。"},
  {L"Input", L"输入方式"},
  {L"Keep the game's intro video", L"保留开场视频"},
  {L"Play starts bin\\larp.exe exactly as series-x.cmd and series-s.cmd do: the same options.ini, the same variables, the same log (logs\\play.log). Those launchers keep working without this program.", L"启动按钮与 series-x.cmd、series-s.cmd 使用相同的 options.ini、环境变量和日志（logs\\play.log）。这两个脚本仍可独立启动游戏。"},
  {L"In Windows", L"Windows 设置"},
  {L"Recommended for this PC", L"适合本机的建议"},
  {L"note", L"说明"},
  {L"you have it", L"已设置"},
  {L"Apply recommended…", L"应用推荐设置…"},
  {L"Checking…", L"检查中…"},
  {L"Check this PC now", L"检查本机配置"},
  {L"Nothing is written until you confirm: the exact lines are shown first, a value you chose stays unless you tick it, and a copy of each file is kept (options.ini.bak, settings.ini.bak).", L"确认前会列出具体改动。你自行设置的值仅在勾选后替换；原文件保留为 options.ini.bak 和 settings.ini.bak。"},
  {L"Graphics mode", L"画质模式"},
  {L"Threads that compile pipelines", L"管线编译线程"},
  {L"high: three quarters of the processor's threads, at most 24. auto: the program's own count, fewer on a PC with 32 GB of memory or less; use it if the first start runs out of memory.", L"high：使用 CPU 线程数的四分之三，最多 24 个；auto：由程序决定，内存不超过 32 GB 时使用较少线程。首次启动内存不足时可选择 auto。"},
  {L"Both are lines of options.ini. A change is written at once, keeps the file's comments, and the file as it was is kept as options.ini.bak.", L"这两项写入 options.ini，修改后立即保存并保留注释。原文件备份为 options.ini.bak。"},
  {L"At start (options.ini)", L"启动设置（options.ini）"},
  {L"Frame-rate cap", L"帧率上限"},
  {L"Budget for streamed textures", L"流式纹理显存预算"},
  {L"Frames a second the game aims for. It wins over the cap in settings.ini and in the game's menu.", L"游戏的目标帧率。此项优先于 settings.ini 和游戏菜单中的帧率上限。"},
  {L"For a card whose memory fills: the game drops texture detail to fit. default is the game's own.", L"显存不足时，游戏会降低纹理细节以符合预算。default 使用游戏默认值。"},
  {L"The \"device removed\" fix in pixel shaders. default: by the card.", L"像素着色器中的“设备移除”错误修复；default 根据显卡决定。"},
  {L"The fix for tearing mouths. default: by the card.", L"修复嘴部画面撕裂；default 根据显卡决定。"},
  {L"Discarded pixels leave at the discard. default: by the card.", L"在丢弃操作处终止被丢弃像素；default 根据显卡决定。"},
  {L"Where the game's threads run", L"游戏线程运行位置"},
  {L"default is fast; ccd binds the game to the first CCD.", L"default 等同于 fast；ccd 将游戏绑定到第一个 CCD。"},
  {L"The title's settings (settings.ini)", L"游戏设置（settings.ini）"},
  {L"There is no settings.ini yet. The first start of the game writes it; its settings are then offered here, with the values the file itself lists.", L"尚无 settings.ini。首次启动游戏后会生成此文件，随后这里将显示其中的设置和可选值。"},
  {L"The game is running and writes settings.ini from its own menu (F10). Change settings there, or here after it has ended.", L"游戏运行时会通过 F10 菜单写入 settings.ini。请在游戏菜单中修改，或退出游戏后在此修改。"},
  {L"(next start): takes effect when the game is started again; the rest at once. Every other key and every comment of settings.ini is kept, and the file as it was stays as settings.ini.bak.", L"标有“下次启动生效”的设置需要重启游戏，其余设置即时生效。保存时保留 settings.ini 中的其他项和注释，原文件备份为 settings.ini.bak。"},
  {L"Open settings.ini", L"打开 settings.ini"},
  {L"Open options.ini", L"打开 options.ini"},
  {L"Copy from a regular LarpCity install", L"从常规版 LarpCity 复制"},
  {L"Copies your game folder setting, saves, settings and shader cache from a Larp folder into this one.", L"将常规版 Larp 目录中的游戏路径、存档、设置及着色器缓存复制到当前目录。"},
  {L"Copies your game folder setting, saves and settings from a Larp folder into this one. This build cannot reuse a copied shader cache, so none is copied.", L"将常规版 Larp 目录中的游戏路径、存档和设置复制到当前目录。本版本无法复用旧版着色器缓存，因此不会复制缓存。"},
  {L"The Larp folder is only read: nothing in it is moved, changed or deleted. You see what will be copied before anything is.", L"源 Larp 目录仅用于读取，其中的文件不会移动、更改或删除。复制前会列出具体内容。"},
  {L"Working…", L"处理中…"},
  {L"Choose the Larp folder…", L"选择 Larp 目录…"},
  {L"NVIDIA shader heap", L"NVIDIA 着色器堆"},
  {L"The driver's shader cache size for larp.exe. Too small a size can end the game with a lost device.", L"显卡驱动为 larp.exe 分配的着色器缓存大小。容量过小可能导致“设备丢失”并退出游戏。"},
  {L"asking larp.exe …", L"正在查询 larp.exe…"},
  {L"not asked yet", L"尚未查询"},
  {L"Size to set", L"设置容量"},
  {L"1024 MiB for cards with 8 to 10 GB, 2048 MiB for 12 GB or more.", L"显存为 8–10 GB 时选 1024 MiB；12 GB 及以上时选 2048 MiB。"},
  {L"Set it (asks for administrator)…", L"设置（需要管理员权限）…"},
  {L"Show the size now", L"查询当前容量"},
  {L"Setting it runs \"larp.exe nv-profile --mb <size>\" as administrator, once, when you press the button. Nothing else the launcher does asks for administrator rights.", L"点击后将以管理员身份执行一次“larp.exe nv-profile --mb <size>”。启动器的其他操作不需要管理员权限。"},
  {L"Asking larp.exe which tools it has …", L"正在查询 larp.exe 支持的工具…"},
  {L"Not in this build: its larp.exe has no nv-profile command yet. A later test brings it; nothing is missing from your install.", L"此版本的 larp.exe 尚不支持 nv-profile 命令，将由后续版本提供；当前安装并未缺少文件。"},
  {L"Folders, logs and reports", L"目录、日志与问题报告"},
  {L"Open mods folder", L"打开模组目录"},
  {L"Open the issue page", L"打开问题反馈页"},
  {L"The zip is made by larp.exe (zip-logs), which takes your user folder's name out of the texts. Look into it before you attach it. The issue page opens in your browser; the launcher sends nothing itself.", L"larp.exe 的 zip-logs 命令会生成压缩包并移除文本中的用户目录名。提交前请检查其内容。反馈页会在浏览器中打开；启动器不会自行发送文件。"},
  {L"The issue page opens in your browser; the launcher sends nothing itself.", L"反馈页会在浏览器中打开；启动器不会自行发送文件。"},
  {L"This build's larp.exe has no zip-logs command yet: attach logs\\play.log and the newest logs\\crash-*.txt yourself. The issue page opens in your browser; the launcher sends nothing itself.", L"此版本尚无 zip-logs 命令，请手动附上 logs\\play.log 和最新的 logs\\crash-*.txt。反馈页会在浏览器中打开；启动器不会自行发送文件。"},
  {L"Installed", L"已安装"},
  {L"unknown build", L"未知版本"},
  {L"The launcher never looks for updates by itself and never downloads or installs anything.", L"启动器不会自动检查、下载或安装更新。"},
  {L"The button makes one request to api.github.com for the public list of LarpCity Neo releases. It sends the name \"LarpNeo-Launcher\" and nothing about you, this PC or your game.", L"点击按钮会向 api.github.com 请求公开的 LarpCity Neo 发布列表，仅发送“LarpNeo-Launcher”名称，不发送你的个人、电脑或游戏信息。"},
  {L"Check for a new Neo test", L"检查 Neo 新版本"},
  {L"The list has no release yet.", L"发布列表中暂无版本。"},
  {L"That is newer than this build.", L"发现更新版本。"},
  {L"You have the newest test.", L"已是最新测试版。"},
  {L"Compare it with the build named above.", L"请与上方的已安装版本比较。"},
  {L"Open the release page", L"打开发布页"},
  {L"Apply recommended settings", L"应用推荐设置"},
  {L"These lines are written when you press Apply. Nothing else in the two files changes; each file is first copied to <name>.bak.", L"点击“应用”后写入以下设置；文件中的其他内容保持不变，原文件先备份为 <name>.bak。"},
  {L"Apply", L"应用"},
  {L"Cancel", L"取消"},
  {L"From", L"来源"},
  {L"To", L"目标"},
  {L"There is nothing to copy from that folder.", L"该目录中没有可复制的内容。"},
  {L"Without it the first start builds the cache once, which can take 30 to 60 minutes.", L"不复制缓存时，首次启动需要生成缓存，可能耗时 30–60 分钟。"},
  {L"Replace this folder's saves and settings with the Larp folder's", L"用源 Larp 目录的存档与设置替换当前副本"},
  {L"This folder has data of its own (the game was started here). It is not deleted: data\\ is renamed to data-before-copy\\ first.", L"当前目录中已有数据。复制前会将 data\\ 重命名为 data-before-copy\\，不会删除原数据。"},
  {L"The Larp folder is only read.", L"源 Larp 目录仅用于读取。"},
  {L"Copy", L"复制"},
  {L"bin\\launch.ps1 is not in this folder; Play takes the game's program name from it.", L"本目录缺少 bin\\launch.ps1；启动器需要从该文件读取游戏程序名称。"},
  {L"No system check yet. larp.exe checks this PC at each start of the game and writes what it recommends to recommended-settings.txt in this folder; start the game once and the result is shown here.", L"尚未进行系统检查。每次启动游戏时，larp.exe 会检查本机并将建议写入本目录的 recommended-settings.txt。启动一次游戏后，此处将显示检查结果。"},
  {L"bin\\larp.exe is not in this folder: put the launcher into the LarpNeo folder.", L"本目录缺少 bin\\larp.exe，请将启动器放入 LarpNeo 目录。"},
  {L"No game folder yet: choose the folder your copy of the game is in.", L"尚未设置游戏目录，请选择游戏文件所在目录。"},
  {L"Copying …", L"正在复制…"},
  {L"Done. Your regular Larp folder is as it was.", L"复制完成，源 Larp 目录保持不变。"},
  {L"larp.exe said nothing", L"larp.exe 未返回信息"},
  {L"Set. Start the game again for it to apply.", L"已设置，重启游戏后生效。"},
  {L"Nothing had to be written.", L"无需写入任何更改。"},
  {L"Applied. Written:", L"已应用，写入了："},
  {L"Picture", L"画面"},
  {L"Upscaling", L"超分辨率"},
  {L"Frame generation", L"帧生成"},
  {L"Card memory", L"显存"},
  {L"Ray tracing", L"光线追踪"},
  {L"Resolution", L"分辨率"},
  {L"Upscaler", L"超分辨率技术"},
  {L"Upscaler mode", L"超分辨率模式"},
  {L"Upscaler sharpening", L"超分辨率锐化"},
  {L"Frame generator", L"帧生成技术"},
  {L"NVIDIA Reflex", L"NVIDIA Reflex"},
  {L"AMD Anti-Lag 2", L"AMD Anti-Lag 2"},
  {L"Texture detail", L"纹理细节"},
  {L"Ray-traced directional shadows", L"光追平行光阴影"},
  {L"Ray-traced local shadows", L"光追局部光源阴影"},
  {L"Ray-traced distant light shadows", L"光追远处光源阴影"},
  {L"Ray-traced dynamic shadows", L"光追动态阴影"},
  {L"BVH quality", L"BVH 质量"},
  {L"RT directional shadows", L"光追平行光阴影"},
  {L"RT local shadows", L"光追局部光源阴影"},
  {L"RT LOD light shadows", L"光追远景灯光阴影"},
  {L"RT dynamic shadows", L"光追动态阴影"},
  {L"Ray-tracing acceleration structure quality", L"光追加速结构质量"},
  {L"this display's size", L"当前显示器分辨率"},
  {L"larger than this display", L"高于当前显示器分辨率"},
  {L"a mode of this display", L"显示器支持"},
  {L"fits this display", L"适合当前显示器"},
  {L"ultrawide", L"超宽屏"},
  {L"recommended-settings.txt has no system check in it", L"recommended-settings.txt 中没有系统检查结果"},
  {L"this package's options.ini has no such key", L"此安装包的 options.ini 不包含该设置项"},
  {L"this package's launchers do not take that value", L"此安装包的启动器不支持该值"},
  {L"there is no settings.ini yet: the first start of the game writes it", L"尚无 settings.ini，首次启动游戏后会生成"},
  {L"this build's settings.ini has no such key", L"此版本的 settings.ini 不包含该设置项"},
  {L"(not set)", L"（未设置）"},
  {L"That is this folder: name the regular Larp folder.", L"你选择的是当前目录，请选择常规版 Larp 的目录。"},
  {L"That is no Larp folder: there is no bin\\larp.exe in it, above it or in the folders in it. Choose the regular Larp folder itself, the one with bin, cache and data in it.", L"此处及其相邻目录未找到 bin\\larp.exe。请选择包含 bin、cache 和 data 的常规版 Larp 目录。"},
  {L"game-dir.txt (where your game is)", L"game-dir.txt（游戏路径）"},
  {L"data\\ (saves and settings.ini), in place of this folder's: its own data\\ is kept as data-before-copy\\", L"data\\（存档和 settings.ini）：替换当前数据；原 data\\ 保留为 data-before-copy\\"},
  {L"data\\ (saves and settings.ini)", L"data\\（存档和 settings.ini）"},
  {L"data\\ NOT copied: this folder already has data (its own saves are kept; tick \"Replace\" below to copy the Larp folder's in their place)", L"不复制 data\\：当前目录已有数据并保留其存档；勾选下方“替换”后可复制源 Larp 的数据"},
  {L"shader cache NOT copied: this build cannot reuse it; the first start rebuilds it (30-60 minutes, once)", L"不复制着色器缓存：此版本无法复用旧缓存，首次启动会重新生成（一次性过程，约 30–60 分钟）"},
  {L"shader cache NOT copied (your choice): the first start builds it once", L"已选择不复制着色器缓存，首次启动时会重新生成"},
  {L"controls.ini (your key bindings)", L"controls.ini（按键绑定）"},
  {L"controls.ini NOT copied: this folder has its own", L"不复制 controls.ini：当前目录已有按键配置"},
  {L"game-dir.txt copied", L"已复制 game-dir.txt"},
  {L"data\\ copied (saves, settings.ini)", L"已复制 data\\（存档、settings.ini）"},
  {L"controls.ini copied", L"已复制 controls.ini"},
  {L"bin\\launch.ps1 does not name the game's program", L"bin\\launch.ps1 中未指定游戏程序"},
  {L"DirectWrite could not be started", L"无法初始化 DirectWrite"},
  {L"card", L"显卡"},
  {L"driver", L"驱动"},
  {L"processor", L"处理器"},
  {L"memory", L"内存"},
  {L"page file", L"页面文件"},
  {L"game drive", L"游戏所在磁盘"},
  {L"display", L"显示器"},
  {L"Windows", L"Windows"},
  {L"default", L"default（默认）"},
  {L"auto", L"auto（自动）"},
  {L"on", L"on（开启）"},
  {L"off", L"off（关闭）"},
  {L"low", L"low（低）"},
  {L"lowest", L"lowest（最低）"},
  {L"medium", L"medium（中）"},
  {L"high", L"high（高）"},
  {L"ultra", L"ultra（极高）"},
  {L"full", L"full（完整）"},
  {L"native", L"native（原生）"},
  {L"quality", L"quality（质量）"},
  {L"ultra quality", L"ultra quality（超高质量）"},
  {L"balanced", L"balanced（平衡）"},
  {L"performance", L"performance（性能）"},
  {L"ultra performance", L"ultra performance（极致性能）"},
  {L"boost", L"boost（增强）"},
  {L"1 level down", L"1 level down（降低一级）"},
  {L"2 levels down", L"2 levels down（降低两级）"},
  {L"Ray-tracing structure quality", L"光追结构质量"},
  {L"Ray-traced sun shadows", L"光追太阳阴影"},
  {L"Ray-traced distant lights", L"光追远处光源"},
  {L"Ray-traced moving shadows", L"光追运动物体阴影"},
  {L"Quality of the ray-tracing structures.", L"光线追踪加速结构的质量。"},
  {L"Ray-traced shadows of the sun.", L"太阳产生的光线追踪阴影。"},
  {L"Ray-traced shadows of local lights.", L"局部光源产生的光线追踪阴影。"},
  {L"Ray-traced shadows of distant lights.", L"远处光源产生的光线追踪阴影。"},
  {L"Ray-traced shadows of moving objects.", L"运动物体的光线追踪阴影。"},
  {L"Output size the title renders at: its window, its back buffers and the targets sized from the output (the render size is a part of it).", L"游戏输出分辨率，同时决定窗口、后台缓冲区和相关渲染目标的尺寸；内部渲染分辨率按此比例计算。"},
  {L"Frames a second the title aims for: the frame interval it asks for and the least step of its game clock.", L"游戏的目标帧率，决定请求的帧间隔及游戏时钟的最小步长。"},
  {L"What upscales the picture: NVIDIA DLSS, AMD FSR (FSR 4 on the AMD cards that have it, else FSR 3.1) or DittoSR (its folder dittosr beside larp.exe, or LARP_DITTOSR_PATH), in place of the title's own, which renders at two thirds of the output size (off).", L"使用 NVIDIA DLSS、AMD FSR 或 DittoSR 取代游戏原有的超分辨率技术。支持 FSR 4 的 AMD 显卡使用 FSR 4，其余使用 FSR 3.1。DittoSR 从 larp.exe 旁的 dittosr 目录或 LARP_DITTOSR_PATH 加载。off 使用游戏自身技术，内部尺寸为输出尺寸的三分之二。"},
  {L"Render size while DLSS, FSR or DittoSR upscales, each side as a part of the output's: native 1 (anti-aliasing alone), ultra quality 0.77, quality 0.667, balanced 0.58, performance 0.5, ultra performance 0.333, to the nearest multiple of 16 pixels.", L"DLSS、FSR 或 DittoSR 的内部渲染尺寸比例：native 1（仅抗锯齿）、ultra quality 0.77、quality 0.667、balanced 0.58、performance 0.5、ultra performance 0.333。尺寸取最接近的 16 像素倍数。"},
  {L"Sharpening of the upscaled picture: FSR's own under FSR, NVIDIA Image Scaling's under DLSS, none with the title's own upscaler. DittoSR sharpens by its own dittosr.ini (sharpness). The title's own sharpening never runs with an upscaler.", L"超分辨率输出锐化：FSR 使用自身锐化，DLSS 使用 NVIDIA Image Scaling，游戏原有超分辨率不应用此锐化。DittoSR 由 dittosr.ini 中的 sharpness 控制。启用超分辨率时不使用游戏自身锐化。"},
  {L"Pictures generated between the title's frames: one to five to each (2x to 6x; FSR and DittoSR make one). Needs DLSS, FSR or DittoSR upscaling.", L"在游戏原始帧之间生成额外帧，每帧插入 1–5 帧（2x–6x；FSR 和 DittoSR 插入 1 帧）。需要启用 DLSS、FSR 或 DittoSR 超分辨率。"},
  {L"What generates the pictures between the title's frames: NVIDIA DLSS frame generation, AMD FSR's, MVFG, the layer's own (any card, up to 6x), or DittoSR's (its ini's frame_gen=1). Each works with each upscaler.", L"选择帧生成技术：NVIDIA DLSS、AMD FSR、兼容层自带的 MVFG（任意显卡，最高 6x），或 DittoSR（其 ini 中 frame_gen=1）。各帧生成技术均可搭配任意超分辨率技术。"},
  {L"The driver starts each frame's game tick as late as the card can take the frame, so what the pad does shows sooner. Boost also holds the card at its highest clock. NVIDIA cards.", L"让 CPU 在 GPU 准备接收下一帧时才开始运算，以降低输入延迟。boost 还会维持显卡最高频率，仅适用于 NVIDIA 显卡。"},
  {L"Streamed textures one or two levels coarser than the title asks for, at every distance: each level down takes about three quarters off the nearest textures' memory on the card. For a card whose memory fills (the VRAM row of the panel, F9).", L"将各距离的流式纹理降低一至两级。每降低一级，近处纹理的显存占用约减少四分之三。适用于显存不足的情况（可在 F9 面板的 VRAM 行查看）。"},
  {L"Not done: the administrator prompt was declined.", L"未执行：管理员权限请求被拒绝。"},
  {L"could not start it as administrator", L"无法以管理员身份启动"},
  {L"it did not finish in two minutes", L"操作未能在两分钟内完成"},
  {L"the request could not be made", L"无法发送请求"},
  {L"could not make a pipe", L"无法创建管道"},
  {L"For older and weaker cards. Recommended for 8 GB or less: low for 6 to 8 GB, lowest for 4 GB. A mode only fills in what you have not chosen yourself.", L"适用于性能较低的显卡：6–8 GB 显存建议 low，4 GB 显存建议 lowest。画质模式只补充你未自行指定的设置。"},
  // Reused from LarpCity's GPL-3.0-or-later en/zh-CN setting catalogue.
  {L"Quality of light through thin surfaces (leaves, cloth).", L"光线穿透薄表面（树叶、布料）的品质。"},
  {L"Light through thin surfaces", L"薄表面透光"},
  {L"Lets the title run work on its asynchronous compute queue.", L"允许游戏在异步计算队列上执行任务。"},
  {L"Asynchronous compute", L"异步计算"},
  {L"Damage models of vehicles and objects.", L"载具和物体的损毁模型。"},
  {L"Damage models", L"损毁模型"},
  {L"Quality of decals.", L"贴花品质。"},
  {L"Decal quality", L"贴花品质"},
  {L"Resolution of decoration textures, as a power-of-two shift down.", L"装饰纹理分辨率的 2 的幂次降级。"},
  {L"Decoration texture shift", L"装饰纹理降级"},
  {L"Quality of deep surfaces (snow, mud, sand that deforms).", L"深层地表（雪地、泥泞、沙地变形）的品质。"},
  {L"Deep surface quality", L"深层地表品质"},
  {L"A frame rate the title keeps beside the cap; no reader of it was found.", L"游戏在上限之外保留的目标帧率，未发现读取方。"},
  {L"Desired frame rate", L"期望帧率"},
  {L"Quality of the sun's screen-space shadows.", L"太阳屏幕空间阴影的品质。"},
  {L"Sun screen-space shadows", L"太阳屏幕阴影"},
  {L"Quality of the sun's shadows.", L"太阳阴影品质。"},
  {L"Sun shadow quality", L"太阳阴影品质"},
  {L"Live brightness offset in EV for the finished picture (-2.0 to +2.0 EV). Works immediately without restarting.", L"成品画面的实时亮度 EV 偏移（-2.0 到 +2.0 EV），无需重启立即生效。"},
  {L"Exposure (EV)", L"曝光 (EV)"},
  {L"The view from the character's eyes, on foot and driving (the title has it, no control of its reaches it). F7 switches it too. Game build 1.0.2.1 only.", L"以角色视角观看，步行和驾驶时均可（游戏自带但没有按键可开启）。也可按 F7 切换。仅限游戏版本 1.0.2.1。"},
  {L"First-person view", L"第一人称视角"},
  {L"Quality of fur.", L"毛发显示品质。"},
  {L"Fur display quality", L"毛发显示品质"},
  {L"The picture's gamma, 2.4 at the title's default of 15 (gamma x 0.0533 + 1.6).", L"画面伽马值，游戏默认 15 对应 2.4（gamma x 0.0533 + 1.6）。"},
  {L"Gamma", L"伽马值"},
  {L"Quality of the global illumination.", L"全局光照品质。"},
  {L"Global illumination quality", L"全局光照品质"},
  {L"The title's graphics preset number; no reader of it was found.", L"游戏画质预设编号，未发现读取方。"},
  {L"Graphics quality preset", L"画质预设"},
  {L"Distance scale of grass detail.", L"草地细节的距离缩放。"},
  {L"Grass detail distance", L"草地细节距离"},
  {L"Memory budget of hair on the card.", L"显卡上的毛发显存预算。"},
  {L"Hair memory budget", L"毛发显存预算"},
  {L"Quality of the hair simulation.", L"毛发物理模拟品质。"},
  {L"Hair simulation quality", L"毛发模拟品质"},
  {L"Experimental radar placement on native ultrawide output.", L"原生超宽屏输出时的实验性雷达位置。"},
  {L"HUD placement", L"HUD 位置"},
  {L"Experimental radar size, anchored at the bottom left.", L"锚定在左下角的实验性雷达尺寸。"},
  {L"HUD scale", L"HUD 缩放"},
  {L"Quality of imposters (flat stand-ins for distant objects).", L"远景平面替代体（Imposter）的品质。"},
  {L"Imposter quality", L"远景替代体品质"},
  {L"Display language for the menu, performance overlay and advisor. Takes effect immediately.", L"菜单、性能面板与诊断提示的显示语言。修改后立即生效。"},
  {L"Language", L"语言"},
  {L"Resolution of lens flares, as a power-of-two division of the screen.", L"镜头光晕分辨率，按屏幕的 2 的幂次缩放。"},
  {L"Lens flare resolution shift", L"镜头光晕分辨率"},
  {L"Quality of the lighting.", L"光照品质。"},
  {L"Lighting quality", L"光照品质"},
  {L"Quality of the shadows of local lights.", L"局部光源阴影品质。"},
  {L"Local shadow quality", L"局部阴影品质"},
  {L"Multisampling of the map.", L"地图多重采样抗锯齿。"},
  {L"Map multisampling", L"地图抗锯齿"},
  {L"Quality of mirror reflections.", L"镜面反射品质。"},
  {L"Mirror quality", L"镜面反射品质"},
  {L"The title's motion blur.", L"游戏自带动态模糊。"},
  {L"Motion blur", L"动态模糊"},
  {L"Longest blur, the limit of the motion blur's length (the title's default is 16).", L"最长模糊距离，限制动态模糊的最大长度（游戏默认 16）。"},
  {L"Motion blur limit", L"动态模糊上限"},
  {L"Strength of the motion blur, a factor on its length (the title's default is 1).", L"动态模糊强度，长度乘数（游戏默认 1）。"},
  {L"Motion blur scale", L"动态模糊强度"},
  {L"Opt-in NVIDIA NVAPI CPU-visible VRAM for NVIDIA GPUs with Resizable BAR / expanded BAR1 (> 256 MiB) when D3D12 GPU_UPLOAD is unavailable (e.g. RTX 20 Turing or Windows 10 / pre-24H2 RTX 30/40/50). Off by default; takes effect on next start.", L"针对开启了 Resizable BAR / 扩展 BAR1 (> 256 MiB) 但无法使用 D3D12 GPU_UPLOAD 的 NVIDIA 显卡（如 RTX 20 系，或 Win10 / 旧版 Win11 下的 RTX 30/40/50 系），可选启用 NVAPI CPU 可写显存 (CVV)。默认关闭，下次启动生效。"},
  {L"NVAPI CPU-Visible VRAM (CVV)", L"NVAPI 显存直写 (CVV)"},
  {L"Distance scale of object detail.", L"物体细节的距离缩放。"},
  {L"Object detail distance", L"物体细节距离"},
  {L"Quality of particles.", L"粒子效果品质。"},
  {L"Particle quality", L"粒子品质"},
  {L"Highest texture quality of people's props.", L"行人配饰最高纹理品质。"},
  {L"People props texture limit", L"行人配饰纹理"},
  {L"Highest texture quality of people.", L"行人最高纹理品质。"},
  {L"People texture limit", L"行人纹理上限"},
  {L"Quality of parallax occlusion mapping.", L"视差遮蔽贴图品质。"},
  {L"Parallax occlusion quality", L"视差遮蔽品质"},
  {L"Quality of reflections.", L"反射品质。"},
  {L"Reflection quality", L"反射品质"},
  {L"The title's own render size as a part of the output size; the picture is then upscaled to the output. Lower is faster and softer. While DLSS or FSR upscales, the upscaler mode sets the size instead.", L"游戏自身渲染尺寸相对输出尺寸的比例；开启 DLSS 或 FSR 时由超分接管。"},
  {L"Render scale (title's)", L"渲染比例 (游戏)"},
  {L"Quality of shadows of see-through surfaces.", L"半透明表面的阴影品质。"},
  {L"See-through shadow quality", L"半透明阴影品质"},
  {L"Tinted shadows of see-through surfaces.", L"半透明表面的染色阴影。"},
  {L"Tinted see-through shadows", L"半透明染色阴影"},
  {L"Quality of grass shadows.", L"草地阴影品质。"},
  {L"Grass shadows", L"草地阴影"},
  {L"Long shadows.", L"长距离阴影。"},
  {L"Long shadows", L"长阴影"},
  {L"Shadows of particles.", L"粒子阴影。"},
  {L"Particle shadows", L"粒子阴影"},
  {L"Soft shadows.", L"柔和阴影。"},
  {L"Soft shadows", L"软阴影"},
  {L"A second sharpening strength, of the advanced part; no reader of it was found.", L"高级设置中的第二锐化强度，未发现读取方。"},
  {L"Sharpening strength (adv.)", L"锐化强度 (高级)"},
  {L"Size under which small objects are not drawn.", L"小于此尺寸的小物体将不会被绘制。"},
  {L"Small object cull size", L"小物体剔除阈值"},
  {L"Samples of the screen-space reflection and occlusion.", L"屏幕空间反射与遮蔽的采样数。"},
  {L"Screen-space samples", L"屏幕空间采样"},
  {L"no hook of the condition of the settings manager's update", L"未挂钩设置管理器的更新条件"},
  {L"neither DLSS nor FSR is there, or no hook of the title's frame reset", L"DLSS 和 FSR 均不可用，或未挂钩游戏帧重置"},
  {L"the title makes its window and back buffers at this size once, at start", L"游戏仅在启动时按此尺寸创建窗口与后台缓冲区"},
  {L"Quality of subsurface scattering (skin and the like).", L"次表面散射品质（皮肤等材质）。"},
  {L"Subsurface scattering", L"次表面散射"},
  {L"Display refreshes a frame; it sets the frame rate only while the frame-rate cap is 0.", L"每帧等待屏幕刷新的次数；仅在帧率上限为 0 时生效。"},
  {L"Sync interval", L"垂直同步间隔"},
  {L"The title's temporal anti-aliasing: 0 turns it off, above 0 on (1 is the title's default).", L"游戏的时间性抗锯齿：0 为关闭，大于 0 为开启（游戏默认 1）。"},
  {L"Temporal anti-aliasing", L"时间性抗锯齿"},
  {L"Tessellation level.", L"曲面细分级别。"},
  {L"Tessellation", L"曲面细分"},
  {L"Texture detail distance scale, all textures.", L"所有纹理的细节距离缩放。"},
  {L"Texture distance, all", L"纹理距离 (全部)"},
  {L"Texture detail distance scale, buildings.", L"建筑纹理的细节距离缩放。"},
  {L"Texture distance, buildings", L"纹理距离 (建筑)"},
  {L"Texture detail distance scale, distant models.", L"远景模型的纹理细节距离缩放。"},
  {L"Texture distance, distant", L"纹理距离 (远景)"},
  {L"Texture detail distance scale, far models, level 1.", L"超远景模型 1 级纹理细节距离缩放。"},
  {L"Texture distance, far 1", L"纹理距离 (超远 1)"},
  {L"Texture detail distance scale, far models, level 2.", L"超远景模型 2 级纹理细节距离缩放。"},
  {L"Texture distance, far 2", L"纹理距离 (超远 2)"},
  {L"Texture detail distance scale, far models, level 3.", L"超远景模型 3 级纹理细节距离缩放。"},
  {L"Texture distance, far 3", L"纹理距离 (超远 3)"},
  {L"Texture detail distance scale, far models, level 4.", L"超远景模型 4 级纹理细节距离缩放。"},
  {L"Texture distance, far 4", L"纹理距离 (超远 4)"},
  {L"Texture detail distance scale, high-detail models.", L"高精度模型的纹理细节距离缩放。"},
  {L"Texture distance, HD models", L"纹理距离 (高清)"},
  {L"Texture detail distance scale, high-detail materials.", L"高细节材质的纹理距离缩放。"},
  {L"Texture distance, high mat.", L"纹理距离 (高材质)"},
  {L"Texture detail distance scale, high-detail models without a parent.", L"无父级高精度模型的纹理细节距离缩放。"},
  {L"Texture distance, lone HD", L"纹理距离 (独立高清)"},
  {L"Texture detail distance scale, low-detail materials.", L"低细节材质的纹理距离缩放。"},
  {L"Texture distance, low mat.", L"纹理距离 (低材质)"},
  {L"Texture detail distance scale, medium-detail materials.", L"中细节材质的纹理距离缩放。"},
  {L"Texture distance, medium mat.", L"纹理距离 (中材质)"},
  {L"Texture detail distance scale, objects.", L"物体纹理的细节距离缩放。"},
  {L"Texture distance, objects", L"纹理距离 (物体)"},
  {L"Texture level bias added by hand (below 0 sharper, above 0 blurrier).", L"手动添加的纹理层级偏移（小于 0 更锐利，大于 0 更模糊）。"},
  {L"Texture level bias", L"纹理层级偏移"},
  {L"Texture quality; no reader of it was found.", L"纹理品质，未发现读取方。"},
  {L"Texture quality", L"纹理品质"},
  {L"Quality of texture streaming.", L"纹理流式加载品质。"},
  {L"Texture streaming quality", L"纹理流式加载"},
  {L"Texture detail upgrades the streamer makes a frame at most.", L"流式加载器每帧最多执行的纹理细节升级次数。"},
  {L"Texture upgrades a frame", L"每帧纹理升级数"},
  {L"Quality of the time-of-day effects.", L"昼夜时间循环效果品质。"},
  {L"Time-of-day quality", L"昼夜效果品质"},
  {L"Lets the title use its transfer queues.", L"允许游戏使用传输队列。"},
  {L"Transfer queues", L"传输队列"},
  {L"Quality of trees.", L"树木品质。"},
  {L"Tree quality", L"树木品质"},
  {L"Tessellation of trees.", L"树木曲面细分。"},
  {L"Tree tessellation", L"树木曲面细分"},
  {L"Vehicles in high detail at once.", L"同时保持高精度模型的载具数量。"},
  {L"High-detail vehicles", L"高精度载具数"},
  {L"Detail bias of vehicles.", L"载具细节偏移。"},
  {L"Vehicle detail bias", L"载具细节偏移"},
  {L"Highest texture quality of vehicles.", L"载具最高纹理品质。"},
  {L"Vehicle texture limit", L"载具纹理上限"},
  {L"Quality of the lighting of volumetric effects.", L"体积效果光照品质。"},
  {L"Volumetric lighting quality", L"体积光照品质"},
  {L"Ray marching of volumetric effects at an unclamped resolution.", L"以未限制分辨率执行体积光线步进。"},
  {L"Volumetric full resolution", L"体积全分辨率"},
  {L"Variable-rate shading.", L"可变速率着色（VRS）。"},
  {L"Variable-rate shading", L"可变速率着色"},
  {L"Quality of the lighting of water.", L"水面光照品质。"},
  {L"Water lighting quality", L"水面光照品质"},
  {L"Quality of water.", L"水面品质。"},
  {L"Water quality", L"水面品质"},
  {L"Width of the water reflection.", L"水面反射宽度。"},
  {L"Water reflection width", L"水面反射宽度"},
  {L"Height of the water reflection.", L"水面反射高度。"},
  {L"Water reflection height", L"水面反射高度"},
  {L"Screen-space reflections on water.", L"水面屏幕空间反射。"},
  {L"Water screen-space reflection", L"水面屏幕反射"},
  {L"Quality of the water simulation.", L"水体模拟品质。"},
  {L"Water simulation quality", L"水体模拟品质"},
  {L"Quality of the water surface wave simulation.", L"水面波浪模拟品质。"},
  {L"Water wave simulation", L"水面波浪模拟"},
  {L"Tessellation of water.", L"水面曲面细分。"},
  {L"Water tessellation", L"水面曲面细分"},
  {L"Highest texture quality of weapons.", L"武器最高纹理品质。"},
  {L"Weapon texture limit", L"武器纹理上限"},
  {L"Quality of the world height-map shadows.", L"世界高度图阴影品质。"},
  {L"Height-map shadow quality", L"高度图阴影品质"},
};

struct Pattern {
  std::wstring_view en;
  std::wstring_view zh;
  bool literal_args = false;
};
inline constexpr Pattern kPatterns[] = {
  // Match the launch error and folder messages before generic resolution
  // notes. Directory and file names may themselves contain the delimiters.
  {L"The game was not started: {0}", L"游戏未能启动：{0}"},
  {L"Game folder: {0}", L"游戏目录：{0}", true},
  {L"Game folder set: {0}.", L"已设置游戏目录：{0}。", true},
  {L"game-dir.txt was written but does not read back as {0}.", L"已写入 game-dir.txt，但重新读取的路径不是 {0}。", true},
  {L"The game's program ({0}) is not in {1}. Choose the game folder again.", L"在 {1} 中未找到游戏程序 {0}，请重新选择游戏目录。", true},
  {L"{0} is not in {1}, above it or in the folders in it. The game folder was left as it was: choose the folder that has {2} in it.", L"在 {1} 及其相邻目录中未找到 {0}。游戏路径保持不变，请选择包含 {2} 的目录。", true},
  {L"Not chosen yet. Choose the folder your copy of the game is in, the one with {0} in it. It is kept in game-dir.txt in this folder, which series-x.cmd and series-s.cmd read too.", L"尚未选择。请选择包含 {0} 的游戏目录。路径保存在本目录的 game-dir.txt 中，series-x.cmd 和 series-s.cmd 也会读取此文件。", true},
  {L"The folder of your copy of the game (the one with {0} in it)", L"选择包含 {0} 的游戏目录", true},
  {L"{0}  –  {1}", L"{0}  –  {1}"},
  {L"{0}, ultrawide", L"{0}，超宽屏"},
  {L"{0} GB card: the game's streamed textures and targets do not fit it", L"显存为 {0} GB，无法容纳游戏的流式纹理和渲染目标"},
  {L"{0} GB card: the game's streamed textures and targets fill it", L"显存为 {0} GB，游戏的流式纹理和渲染目标会将其占满"},
  {L"{0} GB of memory: what the card cannot hold has nowhere to go", L"内存为 {0} GB，不足以承载超出显存容量的数据"},
  {L"{0} GB of memory: fewer compile threads take less of it at the first start", L"内存为 {0} GB，减少编译线程可降低首次启动的内存占用"},
  {L"a page file of {0} GB: what the card cannot hold spills into memory and then into it", L"页面文件为 {0} GB，超出显存的数据会先进入内存，再进入页面文件"},
  {L"the driver's shader cache is {0} MB: pipelines are loaded slowly or made again", L"驱动着色器缓存为 {0} MB，可能导致管线加载缓慢或重复编译"},
  {L"Windows gives this program {0} of the card's {1} MiB: other programs hold the rest (browsers, overlays, recording)", L"显卡共 {1} MiB，Windows 当前分配给本程序 {0} MiB，其余被浏览器、覆盖层或录制软件等程序占用"},
  {L"{0} graphics adapters: the game runs on \"{1}\". If that is not the fast one, set larp.exe to High performance in Windows' graphics settings", L"检测到 {0} 个显卡适配器，游戏运行在“{1}”上。若未使用高性能显卡，请在 Windows 图形设置中将 larp.exe 设为“高性能”"},
  {L"resolution = {0} is above the display's {1}x{2}: the card renders pixels the display does not show", L"resolution = {0} 超过显示器的 {1}x{2}，会渲染显示器无法显示的额外像素"},
  {L"{0} processor threads: with this card the processor is the likelier limit; no graphics setting changes that", L"CPU 有 {0} 个线程，搭配当前显卡时更可能受 CPU 性能限制；调整画质无法解决此限制"},
  {L"{0} ({1}), {2}, Windows gives this program {3} now, driver {4}, hardware ray tracing {5}, {6}", L"{0}（{1}），{2}；当前可用预算 {3}；驱动 {4}；硬件光追：{5}；{6}"},
  {L"{0}, {1} cores, {2} threads, {3}", L"{0}；{1} 核 {2} 线程；{3}"},
  {L"{0}, fast and slow cores", L"{0}；混合大小核"},
  {L"{0}, {1} dies", L"{0}；{1} 个芯片单元"},
  {L"{0}, {1} free; page file {2}", L"{0}；可用 {1}；页面文件 {2}"},
  {L"{0}x{1} at {2} Hz", L"{0}x{1}，{2} Hz"},
  {L"build {0}, GPU scheduling {1}, Game Mode {2}", L"版本 {0}；GPU 调度 {1}；游戏模式 {2}"},
  {L"{0}, on battery", L"{0}；正在使用电池"},
  {L"graphics_mode {0}, Series {1}, resolution {2}, upscaler {3}, upscaler_mode {4}, frame_generation {5}, frame_rate {6}", L"画质模式 {0}；Series {1}；分辨率 {2}；超分辨率 {3}；超分模式 {4}；帧生成 {5}；帧率 {6}"},
  {L"{0} (not chosen)", L"{0}（未自行指定）"},
  {L"{0} = {1}  ({2})", L"{0} = {1}（{2}）"},
  {L"{0} GB of memory: close the browser before the first start, which compiles every pipeline", L"内存为 {0} GB；首次启动会编译所有管线，建议先关闭浏览器"},
  {L"a card with {0} GB: the mode for {1} GB", L"显存为 {0} GB：建议采用适合 {1} GB 的模式"},
  {L"{0} GB of memory: the program's own count of compile threads uses less", L"内存为 {0} GB：由程序决定编译线程数可以减少内存占用"},
  {L"{0} GB cannot hold the targets of {1} beside the textures", L"显存为 {0} GB，无法同时容纳 {1} 的渲染目标和纹理"},
  {L"Graphics mode: {0}", L"画质模式：{0}"},
  {L"Running since {0}. The log is logs\\play.log.", L"开始时间：{0}。日志：logs\\play.log。"},
  {L"{0} (process {1})", L"{0}（进程 {1}）"},
  {L"The game ended with exit code {0}.", L"游戏已退出，退出代码：{0}。"},
  {L"The system check recommends graphics mode {0}", L"系统检查建议画质模式：{0}"},
  {L"{0} recommended changes for this PC. Nothing is applied until you confirm it on This PC.", L"本机有 {0} 项推荐调整，请在“本机配置”中确认后应用。"},
  {L"{0} recommended change for this PC. Nothing is applied until you confirm it on This PC.", L"本机有 {0} 项推荐调整，请在“本机配置”中确认后应用。"},
  {L"you chose {0}", L"你已选择 {0}"},
  {L"now {0}", L"当前为 {0}"},
  {L"{0}. The graphics mode gives this by itself.", L"{0}。此项由画质模式自动提供。"},
  {L"For older and weaker cards. Recommended for 8 GB or less: low for 6 to 8 GB, lowest for 4 GB.{0} A mode only fills in what you have not chosen yourself.", L"适用于性能较低的显卡：6–8 GB 显存建议 low，4 GB 显存建议 lowest。{0}画质模式只补充你未自行指定的设置。"},
  {L" For this PC: {0}.", L"本机建议：{0}。"},
  {L"{0} (not a listed value)", L"{0}（不在可选值中）"},
  {L"{0} (next start)", L"{0}（下次启动生效）"},
  {L"{0} options.ini's cap ({1}) wins over this one.", L"{0} 此项会被 options.ini 中的帧率上限 {1} 覆盖。"},
  {L"Cannot be applied: {0}.", L"无法应用：{0}。"},
  {L"You chose {0} yourself; tick it to replace it. {1}", L"你自行选择了 {0}，勾选后才会替换。{1}"},
  {L"The graphics mode gives this by itself; no line is needed. {0}", L"此项由画质模式自动提供，无需单独写入。{0}"},
  {L"Copy the shader cache ({0})", L"复制着色器缓存（{0}）"},
  {L"{0}. Open options.ini and correct the line; series-x.cmd would stop at it too.", L"{0}。请打开 options.ini 修正该行；series-x.cmd 也会因这一错误停止。"},
  {L"From recommended-settings.txt, written by larp.exe at the start of {0}.", L"来自 recommended-settings.txt，由 larp.exe 在 {0} 启动时生成。"},
  {L"The game folder could not be kept: {0}.", L"无法保存游戏目录：{0}。"},
  {L"larp.exe nv-profile ended with exit code {0}: nothing was set.", L"larp.exe nv-profile 已退出，退出代码 {0}；未更改设置。"},
  {L"(larp.exe zip-logs ended with exit code {0}; attach logs\\play.log itself.)", L"（larp.exe zip-logs 退出代码：{0}；请直接附上 logs\\play.log。）"},
  {L"{0}. Nothing was changed; the releases are at {1}.", L"{0}。未进行任何更改；发布页：{1}。"},
  {L"Not applied: {0}.", L"未能应用：{0}。"},
  {L"cache\\{0} (only the files this folder lacks)", L"cache\\{0}（仅复制当前目录缺少的文件）"},
  {L"cache to copy: {0}", L"将复制的缓存：{0}"},
  {L"Not enough space: the cache needs {0}, {1} is free. Free some space, or copy without the cache (Neo then builds its own at the first start).", L"磁盘空间不足：缓存需要 {0}，可用空间为 {1}。请释放空间或不复制缓存，由 Neo 在首次启动时重新生成。"},
  {L"could not make {0}: {1}", L"无法创建 {0}：{1}"},
  {L"could not read {0}: {1}", L"无法读取 {0}：{1}"},
  {L"copying {0} failed: Windows error {1}", L"复制 {0} 失败，Windows 错误 {1}"},
  {L"this folder's data\\ could not be renamed to {0} (Windows error {1}); nothing of it was changed. Is the game still running?", L"无法将当前 data\\ 重命名为 {0}（Windows 错误 {1}）；原数据未更改。请检查游戏是否仍在运行。"},
  {L"this folder's data\\ kept as {0}\\", L"当前 data\\ 已保留为 {0}\\"},
  {L"cache\\{0} copied", L"已复制 cache\\{0}"},
  {L"bin\\ is from another test (bin\\package.txt: {0}, BUILD.txt: {1}): extract the zip into an empty folder", L"bin\\ 来自其他测试版（bin\\package.txt：{0}，BUILD.txt：{1}），请将安装包解压到空目录。"},
  {L"{0}: Windows error {1}", L"{0}：Windows 错误 {1}"},
  {L"could not start {0}", L"无法启动 {0}"},
  {L"could not write {0}", L"无法写入 {0}"},
  {L"{0} is not there", L"未找到 {0}"},
  {L"{0} did not finish in {1} seconds", L"{0} 未能在 {1} 秒内完成"},
  {L"GitHub answered {0} (try again later)", L"GitHub 返回 {0}，请稍后重试"},
  {L"{0} is default, on or off", L"{0} 的有效值为 default、on 或 off"},
  {L"options.ini: {0}, not {1}", L"options.ini：{0}，当前的 {1} 无效"},
  {L"Newest: {0}", L"最新版本：{0}"},
  {L"{0} (published {1})", L"{0}（发布时间：{1}）"},
};

// A pattern is a whole display string, with numbered placeholders. Match fixed
// text instead of doing word replacements, so paths, URLs, IDs and log fragments
// cannot accidentally be translated. The patterns use each placeholder once.
inline bool match_at(std::wstring_view source, std::wstring_view pattern,
                     std::array<std::wstring_view, 10>& args, size_t from, size_t at) {
  const size_t open = pattern.find(L'{', at);
  const auto literal = pattern.substr(at, open == std::wstring_view::npos ? pattern.size() - at : open - at);
  if (source.substr(from, literal.size()) != literal) return false;
  from += literal.size();
  if (open == std::wstring_view::npos) return from == source.size();
  if (open + 2 >= pattern.size() || pattern[open + 2] != L'}' ||
      pattern[open + 1] < L'0' || pattern[open + 1] > L'9') return false;
  const size_t index = static_cast<size_t>(pattern[open + 1] - L'0');
  at = open + 3;
  const size_t next = pattern.find(L'{', at);
  const auto delimiter = pattern.substr(at, next == std::wstring_view::npos ? pattern.size() - at : next - at);
  if (next == std::wstring_view::npos) {
    // The final literal is a suffix, not the first punctuation in a file path.
    if (!source.ends_with(delimiter) || source.size() - delimiter.size() < from) return false;
    args[index] = source.substr(from, source.size() - delimiter.size() - from);
    return true;
  }
  if (delimiter.empty()) return false; // No catalogue pattern has adjacent placeholders.
  // A delimiter can occur inside a captured path or description. Backtrack until
  // the remaining fixed text and suffix also match the whole source string.
  for (size_t end = source.find(delimiter, from); end != std::wstring_view::npos;
       end = source.find(delimiter, end + 1)) {
    args[index] = source.substr(from, end - from);
    if (match_at(source, pattern, args, end, at)) return true;
  }
  return false;
}
inline bool match(std::wstring_view source, std::wstring_view pattern,
                  std::array<std::wstring_view, 10>& args) {
  // Report rows contain several independent lines. A placeholder must never
  // absorb the preceding setting or path while matching a later sentence.
  if (source.find_first_of(L"\r\n") != std::wstring_view::npos) return false;
  return match_at(source, pattern, args, 0, 0);
}

inline bool is_literal_location(std::wstring_view value) {
  if (value.starts_with(L"http://") || value.starts_with(L"https://") || value.starts_with(L"file://")) return true;
  const bool drive = value.size() >= 3 && ((value[0] >= L'A' && value[0] <= L'Z') ||
      (value[0] >= L'a' && value[0] <= L'z')) && value[1] == L':' && (value[2] == L'\\' || value[2] == L'/');
  const bool unc = value.starts_with(L"\\\\");
  if (!drive && !unc) return false;
  // Additional colons and line breaks distinguish a composed error from a path,
  // e.g. E:\\Games\\title.exe: Windows error 5. Such messages still get translated.
  return value.find_first_of(L"\r\n:", drive ? 2 : 0) == std::wstring_view::npos;
}

inline std::wstring text(std::wstring_view value, int depth = 0) {
  if (value.empty() || depth > 5) return std::wstring(value);
  if (is_literal_location(value)) return std::wstring(value);
  for (const Text& pair : kText)
    if (pair.en == value) return std::wstring(pair.zh);
  for (const Pattern& pair : kPatterns) {
    std::array<std::wstring_view, 10> args{};
    if (!match(value, pair.en, args)) continue;
    // Numeric hardware facts must not consume the beginning of an enclosing
    // message such as "You chose ... yourself; ... 8 GB cannot hold ...".
    if (pair.en.starts_with(L"{0} GB") &&
        (args[0].empty() || args[0].find_first_not_of(L"0123456789.") != std::wstring_view::npos)) continue;
    std::wstring out;
    for (size_t i = 0; i < pair.zh.size(); ++i) {
      if (pair.zh[i] == L'{' && i + 2 < pair.zh.size() && pair.zh[i + 2] == L'}' &&
          pair.zh[i + 1] >= L'0' && pair.zh[i + 1] <= L'9') {
        const auto arg = args[static_cast<size_t>(pair.zh[i + 1] - L'0')];
        if (pair.literal_args) out += arg;
        else out += text(arg, depth + 1);
        i += 2;
      } else {
        out += pair.zh[i];
      }
    }
    return out;
  }
  // Some banners and copy previews contain independent complete lines.
  if (value.find(L'\n') != std::wstring_view::npos) {
    std::wstring out;
    size_t from = 0;
    while (from < value.size()) {
      const size_t end = value.find(L'\n', from);
      out += text(value.substr(from, end == std::wstring_view::npos ? value.size() - from : end - from), depth + 1);
      if (end == std::wstring_view::npos) break;
      out += L'\n';
      from = end + 1;
    }
    return out;
  }
  // The report adds a full stop to reasons that the confirmation sheet shows
  // without one. Both forms share the same translation.
  if (value.ends_with(L'.')) {
    const auto bare = value.substr(0, value.size() - 1);
    std::wstring translated = text(bare, depth + 1);
    if (translated != bare) {
      if (!translated.ends_with(L'。') && !translated.ends_with(L'.')) translated += L'。';
      return translated;
    }
  }
  return std::wstring(value);
}

inline void items(std::vector<ui::Item>& values) {
  for (auto& item : values) {
    if (!item.localize) continue;
    // The Play page and copy sheet put the path alone into these facts.
    const bool path = item.kind == ui::Kind::Fact &&
                      (item.text == L"Folder" || item.text == L"From" || item.text == L"To");
    item.text = text(item.text);
    if (!path) item.note = text(item.note);
    for (auto& option : item.options) option = text(option);
    // Scrolling and resizing lay out the same View again. Never parse a
    // translated sentence with an embedded path as a new English template.
    item.localize = false;
  }
}
inline void view(ui::View& value) {
  for (auto& nav : value.nav) nav = text(nav);
  items(value.items);
  if (value.sheet) {
    value.sheet->title = text(value.sheet->title);
    items(value.sheet->items);
  }
}
}  // namespace larp::launcher::zh_cn
