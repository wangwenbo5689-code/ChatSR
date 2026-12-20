export interface ChatSRDesktopBridge {
  isElectron: boolean;
  platform: string;
  getInfo: () => Promise<{ version: string; serverUrl: string; isPackaged: boolean }>;
  restartBackend: () => Promise<boolean>;
  openLogs: () => Promise<string>;
  openExternal: (url: string) => Promise<boolean>;
}

declare global {
  interface Window {
    chatsrDesktop?: ChatSRDesktopBridge;
  }
}

export {};
