import { createApp } from "vue";

import App from "./App.vue";
import { initRouter } from "./state";
import "katex/dist/katex.min.css";
import "./styles/markdown.css";
import "./style.css";

initRouter();
createApp(App).mount("#app");
