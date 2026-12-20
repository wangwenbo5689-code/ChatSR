# ChatSR 桌面版（Electron）

独立封装于 `desktop/` 目录，保留原有浅色 UI 设计并采用极简无边框桌面顶部标题栏（依次集成 `ChatSR`、收起/展开侧边栏、页面后退/前进与会话搜索，同时自动隐藏侧边栏重复顶栏），支持自动拉起本地 FastAPI 科研引擎、系统托盘驻留与 Windows `.exe` 打包。

## 特性说明

- **一键直启本地引擎**：双击 `desktop/dist/win-unpacked/ChatSR.exe` 时自动向上定位项目工作区根目录（存在 `app/api/fastapi_app.py` 与 `config.ini`），优先使用项目 `.venv\Scripts\python.exe`、`.env`、`models/` 与 `data/` 启动本地 FastAPI 服务（冷启动超时 90 秒）；独立打包部署时则回退至 `resources/backend` 与 `userData/data`。
- **桌面原生集成**：显式配置 `ChatSR` 应用标识（`app.setName` / `AppUserModelId` / Windows PE 版本信息）与自定义应用图标。

## 开发运行

在仓库根目录已配置好 `.venv` 与前端构建产物后：

```bash
cd desktop
npm install
npm start
```

## 打包 Windows `.exe`

```bash
cd desktop
# 生成绿色免安装目录（desktop/dist/win-unpacked/ChatSR.exe）
npm run dist:dir

# 生成 Windows 安装包 + Portable 便携版（desktop/dist/）
npm run dist:win
```

> 说明：打包产物默认包含 `app/`、`frontend/dist/`、`config.ini` 与 `requirements.txt`。若需在无 Python 环境的电脑上纯离线运行，可将精简 `.venv` 一并放入打包后的 `resources/backend/.venv/` 目录，或设置环境变量 `CHATSR_PYTHON` 指向目标 Python 解释器。
