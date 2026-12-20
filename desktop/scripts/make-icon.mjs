/**
 * 确保桌面端 Windows .ico 图标与 desktop/assets/icon.png 保持同步。
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ASSETS_DIR = path.resolve(__dirname, "../assets");
const SIZE = 256;

function wrapPngInIco(pngBuf, size = 256) {
  const header = Buffer.alloc(6);
  header.writeUInt16LE(0, 0);
  header.writeUInt16LE(1, 2);
  header.writeUInt16LE(1, 4);

  const entry = Buffer.alloc(16);
  entry[0] = size >= 256 ? 0 : size;
  entry[1] = size >= 256 ? 0 : size;
  entry[2] = 0;
  entry[3] = 0;
  entry.writeUInt16LE(1, 4);
  entry.writeUInt16LE(32, 6);
  entry.writeUInt32LE(pngBuf.length, 8);
  entry.writeUInt32LE(6 + 16, 12);
  return Buffer.concat([header, entry, pngBuf]);
}

fs.mkdirSync(ASSETS_DIR, { recursive: true });
const pngOut = path.join(ASSETS_DIR, "icon.png");
const icoOut = path.join(ASSETS_DIR, "icon.ico");

if (!fs.existsSync(pngOut)) {
  throw new Error(`Missing desktop icon source: ${pngOut}`);
}

if (fs.existsSync(icoOut)) {
  console.log(`Keeping existing ${pngOut} & icon.ico`);
} else {
  const pngBuf = fs.readFileSync(pngOut);
  const icoBuf = wrapPngInIco(pngBuf, SIZE);
  fs.writeFileSync(icoOut, icoBuf);
  console.log(`Generated ${icoOut} from ${pngOut}`);
}
