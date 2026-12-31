import { readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { build } from "esbuild";

const [prepared, output] = process.argv.slice(2);
if (!prepared || !output) throw new Error("Usage: node build.mjs <prepared directory> <demo.html>");
const app = path.dirname(fileURLToPath(import.meta.url));
const [template, scene, background, laptop, sparkLicense, threeLicense, bundle] = await Promise.all([
  readFile(path.join(app, "index.html"), "utf8"),
  readFile(path.join(prepared, "scene.json"), "utf8"),
  readFile(path.join(prepared, "background.ply.gz")),
  readFile(path.join(prepared, "laptop.ply.gz")),
  readFile(new URL("./node_modules/@sparkjsdev/spark/LICENSE", import.meta.url), "utf8"),
  readFile(new URL("./node_modules/three/LICENSE", import.meta.url), "utf8"),
  build({ entryPoints: [path.join(app, "viewer.js")], bundle: true, minify: true,
          legalComments: "inline", format: "iife", write: false, target: "chrome122" }),
]);
const assets = [
  ["scene-data", scene],
  ["background-data", background.toString("base64")],
  ["laptop-data", laptop.toString("base64")],
  ["third-party-licenses", `Spark\n${sparkLicense}\nThree.js\n${threeLicense}`],
].map(([id, value]) => `<script id="${id}" type="application/octet-stream">${value}</script>`).join("\n");
const script = bundle.outputFiles[0].text.replaceAll(/<\/script/gi, "<\\/script");
await writeFile(output, template.replace("<!--SCENE_DATA-->", () => assets)
  .replace("<!--DEMO_SCRIPT-->", () => `<script>${script}</script>`));
