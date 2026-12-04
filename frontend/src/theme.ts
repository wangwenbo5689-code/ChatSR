import type { GlobalThemeOverrides } from "naive-ui";

export const themeOverrides: GlobalThemeOverrides = {
  common: {
    primaryColor: "#111827",
    primaryColorHover: "#000000",
    primaryColorPressed: "#000000",
    primaryColorSuppl: "#374151",
    infoColor: "#0ea5e9",
    successColor: "#16a34a",
    warningColor: "#d97706",
    errorColor: "#dc2626",
    textColorBase: "#111827",
    textColor1: "#111827",
    textColor2: "#4b5563",
    textColor3: "#9ca3af",
    borderColor: "#e5e7eb",
    dividerColor: "#f3f4f6",
    bodyColor: "#f9fafb",
    cardColor: "#ffffff",
    modalColor: "#ffffff",
    popoverColor: "#ffffff",
    borderRadius: "12px",
    borderRadiusSmall: "8px",
    fontSize: "14px",
    fontFamily:
      '"Inter", "Segoe UI Variable Text", "Segoe UI", "Noto Sans CJK SC", "Microsoft YaHei UI", "Microsoft YaHei", "DengXian", "PingFang SC", "Noto Sans SC", sans-serif',
    fontFamilyMono: '"JetBrains Mono", "Cascadia Mono", "Cascadia Code", Consolas, monospace',
  },
  Card: {
    borderColor: "#e5e7eb",
    boxShadow: "0 1px 2px rgba(0, 0, 0, 0.04), 0 1px 3px rgba(0, 0, 0, 0.06)",
  },
  Button: {
    borderRadiusMedium: "10px",
    borderRadiusSmall: "8px",
    fontWeightText: "500",
  },
  Input: {
    borderRadius: "10px",
  },
  Select: {
    peers: {
      InternalSelection: {
        borderRadius: "10px",
      },
    },
  },
  DataTable: {
    thColor: "#f9fafb",
    thTextColor: "#6b7280",
    tdColor: "#ffffff",
    tdColorHover: "#f9fafb",
    borderColor: "#f3f4f6",
  },
  Tag: {
    borderRadius: "999px",
  },
  Slider: {
    railColor: "#e5e7eb",
    fillColor: "#111827",
    handleColor: "#111827",
  },
  Drawer: {
    color: "#ffffff",
  },
  Modal: {
    color: "#ffffff",
  },
};
