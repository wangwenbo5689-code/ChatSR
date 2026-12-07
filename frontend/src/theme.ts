import type { GlobalThemeOverrides } from "naive-ui";

export const themeOverrides: GlobalThemeOverrides = {
  common: {
    primaryColor: "#1a73e8",
    primaryColorHover: "#0b57d0",
    primaryColorPressed: "#0842a0",
    primaryColorSuppl: "#4285f4",
    infoColor: "#1a73e8",
    successColor: "#137333",
    warningColor: "#b06000",
    errorColor: "#c5221f",
    textColorBase: "#1f1f1f",
    textColor1: "#1f1f1f",
    textColor2: "#444746",
    textColor3: "#5f6368",
    borderColor: "#dde3ea",
    dividerColor: "#e8edf3",
    bodyColor: "#ffffff",
    cardColor: "#ffffff",
    modalColor: "#ffffff",
    popoverColor: "#ffffff",
    borderRadius: "16px",
    borderRadiusSmall: "12px",
    fontSize: "15px",
    fontSizeMedium: "15px",
    fontSizeSmall: "14px",
    fontSizeTiny: "13px",
    fontFamily:
      '"Google Sans Text", "Google Sans", "Inter", "Segoe UI Variable Text", "Segoe UI", "PingFang SC", "Microsoft YaHei UI", "Noto Sans SC", sans-serif',
    fontFamilyMono: '"JetBrains Mono", "Cascadia Mono", "Cascadia Code", Consolas, monospace',
  },
  Card: {
    borderColor: "#e3e8ef",
    borderRadius: "22px",
    boxShadow: "none",
    paddingMedium: "24px 28px",
    paddingSmall: "22px 26px",
  },
  Button: {
    borderRadiusMedium: "999px",
    borderRadiusSmall: "999px",
    borderRadiusTiny: "999px",
    fontWeightText: "500",
  },
  Input: {
    borderRadius: "14px",
    borderHover: "1px solid #a8c7fa",
    borderFocus: "1px solid #1a73e8",
    boxShadowFocus: "0 0 0 3px rgba(26, 115, 232, 0.14)",
  },
  Select: {
    peers: {
      InternalSelection: {
        borderRadius: "14px",
      },
    },
  },
  DataTable: {
    thColor: "#f0f4f9",
    thTextColor: "#444746",
    tdColor: "#ffffff",
    tdColorHover: "#f8fafd",
    borderColor: "#e8edf3",
    borderRadius: "16px",
  },
  Tag: {
    borderRadius: "999px",
  },
  Slider: {
    railColor: "#dde3ea",
    fillColor: "#1a73e8",
    handleColor: "#1a73e8",
  },
  Switch: {
    railColorActive: "#1a73e8",
  },
  Drawer: {
    color: "#ffffff",
  },
  Modal: {
    color: "#ffffff",
    borderRadius: "24px",
  },
};
