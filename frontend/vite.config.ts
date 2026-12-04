/// <reference types="vitest/config" />
import { defineConfig } from "vite";
import vue from "@vitejs/plugin-vue";

// 开发时把 /api 代理到 FastAPI（真实后端默认 8000 端口），
// 生产构建产物由 FastAPI 直接托管，见 app/api/fastapi_app.py。
export default defineConfig({
  plugins: [vue()],
  // `npm run test`：只测纯逻辑（SSE 分发、Markdown/公式渲染），不挂载组件。
  test: {
    environment: "node",
    include: ["src/**/*.test.ts"],
  },
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8000",
        changeOrigin: true,
      },
    },
  },
  build: {
    outDir: "dist",
    emptyOutDir: true,
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (!id.includes("node_modules")) return undefined;
          if (id.includes("markdown-it")) return "vendor-markdown";
          if (id.includes("@heroicons/vue")) return "vendor-icons";
          return undefined;
        },
      },
    },
  },
});
