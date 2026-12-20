const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("chatsrDesktop", {
  isElectron: true,
  platform: process.platform,
  getInfo: () => ipcRenderer.invoke("chatsr:get-info"),
  restartBackend: () => ipcRenderer.invoke("chatsr:restart-backend"),
  openLogs: () => ipcRenderer.invoke("chatsr:open-logs"),
  openExternal: (url) => ipcRenderer.invoke("chatsr:open-external", url),
});
