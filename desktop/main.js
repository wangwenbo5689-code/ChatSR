const { app, BrowserWindow, Menu, Tray, ipcMain, shell } = require("electron");
const { spawn, execFile } = require("node:child_process");
const fs = require("node:fs");
const http = require("node:http");
const path = require("node:path");

app.setName("ChatSR");
if (process.platform === "win32") {
  app.setAppUserModelId("com.chatsr.desktop");
}

const SERVER_HOST = "127.0.0.1";
const SERVER_PORT = Number(process.env.CHATSR_PORT || 8000);
const SERVER_URL = `http://${SERVER_HOST}:${SERVER_PORT}`;
const HEALTH_URL = `${SERVER_URL}/api/health`;

let mainWindow = null;
let tray = null;
let backendProc = null;
let ownedBackend = false;
let isQuitting = false;

function findWorkspaceBackendRoot() {
  let cursor = path.dirname(process.execPath);
  for (let i = 0; i < 6; i += 1) {
    if (
      fs.existsSync(path.join(cursor, "app", "api", "fastapi_app.py")) &&
      fs.existsSync(path.join(cursor, "config.ini"))
    ) {
      return cursor;
    }
    const parent = path.dirname(cursor);
    if (!parent || parent === cursor) break;
    cursor = parent;
  }
  return null;
}

function getBackendRoot() {
  if (!app.isPackaged) {
    return { root: path.resolve(__dirname, ".."), isWorkspace: true };
  }
  const workspaceRoot = findWorkspaceBackendRoot();
  if (workspaceRoot) {
    return { root: workspaceRoot, isWorkspace: true };
  }
  const packagedBackend = path.join(process.resourcesPath, "backend");
  if (fs.existsSync(packagedBackend)) {
    return { root: packagedBackend, isWorkspace: false };
  }
  return { root: path.resolve(__dirname, ".."), isWorkspace: true };
}

function getLogFilePath() {
  const logDir = path.join(app.getPath("userData"), "logs");
  fs.mkdirSync(logDir, { recursive: true });
  return path.join(logDir, "backend.log");
}

function resolvePythonExecutable(backendRoot) {
  const candidates = [
    process.env.CHATSR_PYTHON,
    path.join(backendRoot, ".venv", "Scripts", "python.exe"),
    path.join(backendRoot, ".venv", "bin", "python"),
    path.resolve(__dirname, "..", ".venv", "Scripts", "python.exe"),
    "python",
  ].filter(Boolean);

  for (const candidate of candidates) {
    if (candidate === "python" || fs.existsSync(candidate)) {
      return candidate;
    }
  }
  return "python";
}

function checkHealth(timeoutMs = 1500) {
  return new Promise((resolve) => {
    const req = http.get(HEALTH_URL, { timeout: timeoutMs }, (res) => {
      res.resume();
      resolve(res.statusCode === 200);
    });
    req.on("error", () => resolve(false));
    req.on("timeout", () => {
      req.destroy();
      resolve(false);
    });
  });
}

function setSplashStatus(message, isError = false) {
  if (!mainWindow || mainWindow.isDestroyed()) return;
  const escaped = JSON.stringify(String(message || ""));
  mainWindow.webContents
    .executeJavaScript(`window.__setSplashStatus && window.__setSplashStatus(${escaped}, ${Boolean(isError)})`)
    .catch(() => {});
}

function killBackendProcess() {
  if (!backendProc || !ownedBackend) return;
  const pid = backendProc.pid;
  backendProc = null;
  ownedBackend = false;
  if (!pid) return;

  if (process.platform === "win32") {
    execFile("taskkill", ["/pid", String(pid), "/T", "/F"], () => {});
  } else {
    try {
      process.kill(-pid, "SIGTERM");
    } catch {
      try {
        process.kill(pid, "SIGTERM");
      } catch {
        /* ignore */
      }
    }
  }
}

async function startBackendIfNeeded() {
  if (await checkHealth()) {
    ownedBackend = false;
    return true;
  }

  const { root: backendRoot, isWorkspace } = getBackendRoot();
  const pythonExe = resolvePythonExecutable(backendRoot);
  const dataDir = isWorkspace
    ? path.join(backendRoot, "data")
    : path.join(app.getPath("userData"), "data");
  fs.mkdirSync(dataDir, { recursive: true });

  const logStream = fs.createWriteStream(getLogFilePath(), { flags: "a" });
  logStream.write(
    `\n=== [${new Date().toISOString()}] Starting ChatSR backend: ${pythonExe} (cwd=${backendRoot}, dataDir=${dataDir}) ===\n`,
  );

  setSplashStatus("正在启动本地科研引擎与文献索引…");
  backendProc = spawn(pythonExe, ["-m", "app.api.fastapi_app"], {
    cwd: backendRoot,
    windowsHide: true,
    env: {
      ...process.env,
      PYTHONIOENCODING: "utf-8",
      CHATSR_PORT: String(SERVER_PORT),
      CHATSR_DATA_DIR: dataDir,
    },
    stdio: ["ignore", "pipe", "pipe"],
  });
  ownedBackend = true;

  backendProc.stdout?.pipe(logStream);
  backendProc.stderr?.pipe(logStream);

  backendProc.on("exit", (code) => {
    logStream.write(`\n=== [${new Date().toISOString()}] Backend exited with code ${code} ===\n`);
    if (!isQuitting && ownedBackend) {
      setSplashStatus(`本地服务已退出（代码 ${code}），请查看日志或重试`, true);
    }
    ownedBackend = false;
    backendProc = null;
  });

  const deadline = Date.now() + 90_000;
  while (Date.now() < deadline) {
    if (await checkHealth(1200)) {
      return true;
    }
    if (!backendProc) {
      return false;
    }
    await new Promise((r) => setTimeout(r, 800));
  }
  setSplashStatus("本地服务启动超时，请检查日志后重试", true);
  return false;
}

async function bootIntoApp() {
  const ready = await startBackendIfNeeded();
  if (ready && mainWindow && !mainWindow.isDestroyed()) {
    await mainWindow.loadURL(SERVER_URL);
  }
}

function createWindow() {
  Menu.setApplicationMenu(null);
  const icoPath = path.join(__dirname, "assets", "icon.ico");
  const pngPath = path.join(__dirname, "assets", "icon.png");
  const iconPath = process.platform === "win32" && fs.existsSync(icoPath) ? icoPath : pngPath;

  mainWindow = new BrowserWindow({
    width: 1360,
    height: 860,
    minWidth: 960,
    minHeight: 640,
    title: "ChatSR",
    icon: fs.existsSync(iconPath) ? iconPath : undefined,
    backgroundColor: "#f8fafd",
    autoHideMenuBar: true,
    titleBarStyle: "hidden",
    titleBarOverlay: {
      color: "#f0f4f9",
      symbolColor: "#444746",
      height: 38,
    },
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: false,
    },
  });

  mainWindow.webContents.setWindowOpenHandler(({ url }) => {
    if (url && !url.startsWith(SERVER_URL)) {
      void shell.openExternal(url);
      return { action: "deny" };
    }
    return { action: "allow" };
  });

  mainWindow.webContents.on("will-navigate", (event, url) => {
    if (url && !url.startsWith(SERVER_URL) && !url.startsWith("file://")) {
      event.preventDefault();
      void shell.openExternal(url);
    }
  });

  mainWindow.on("close", (event) => {
    if (!isQuitting && tray) {
      event.preventDefault();
      mainWindow.hide();
    }
  });

  void mainWindow.loadFile(path.join(__dirname, "splash.html")).then(() => bootIntoApp());
}

function createTray() {
  const icoPath = path.join(__dirname, "assets", "icon.ico");
  const pngPath = path.join(__dirname, "assets", "icon.png");
  const iconPath = process.platform === "win32" && fs.existsSync(icoPath) ? icoPath : pngPath;
  if (!fs.existsSync(iconPath)) return;
  tray = new Tray(iconPath);
  tray.setToolTip("ChatSR 科研文献工作台");
  const menu = Menu.buildFromTemplate([
    {
      label: "显示主窗口",
      click: () => {
        if (!mainWindow) return;
        mainWindow.show();
        mainWindow.focus();
      },
    },
    {
      label: "在浏览器打开",
      click: () => void shell.openExternal(SERVER_URL),
    },
    {
      label: "重启本地后端",
      click: async () => {
        killBackendProcess();
        if (mainWindow && !mainWindow.isDestroyed()) {
          await mainWindow.loadFile(path.join(__dirname, "splash.html"));
        }
        await bootIntoApp();
      },
    },
    {
      label: "查看后端日志",
      click: () => void shell.openPath(getLogFilePath()),
    },
    { type: "separator" },
    {
      label: "退出 ChatSR",
      click: () => {
        isQuitting = true;
        app.quit();
      },
    },
  ]);
  tray.setContextMenu(menu);
  tray.on("double-click", () => {
    if (!mainWindow) return;
    mainWindow.show();
    mainWindow.focus();
  });
}

ipcMain.handle("chatsr:get-info", () => ({
  version: app.getVersion(),
  serverUrl: SERVER_URL,
  isPackaged: app.isPackaged,
}));

ipcMain.handle("chatsr:restart-backend", async () => {
  killBackendProcess();
  return await bootIntoApp();
});

ipcMain.handle("chatsr:open-logs", () => {
  return shell.openPath(getLogFilePath());
});

ipcMain.handle("chatsr:open-external", (_event, url) => {
  if (typeof url === "string" && /^https?:\/\//i.test(url)) {
    return shell.openExternal(url);
  }
  return false;
});

const gotLock = app.requestSingleInstanceLock();
if (!gotLock) {
  app.quit();
} else {
  app.on("second-instance", () => {
    if (mainWindow) {
      if (mainWindow.isMinimized()) mainWindow.restore();
      mainWindow.show();
      mainWindow.focus();
    }
  });

  app.whenReady().then(() => {
    createTray();
    createWindow();
  });

  app.on("before-quit", () => {
    isQuitting = true;
    killBackendProcess();
  });

  app.on("window-all-closed", () => {
    if (process.platform !== "darwin") {
      app.quit();
    }
  });
}
