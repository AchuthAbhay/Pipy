// CodeMirror 6 for pipy's web UI, exposed as window.CM. Rebuild with: npm ci && npm run build
import { basicSetup } from "codemirror";
import { EditorView, keymap } from "@codemirror/view";
import { EditorState, Compartment } from "@codemirror/state";
import { indentWithTab } from "@codemirror/commands";
import { oneDark } from "@codemirror/theme-one-dark";
import {
  unifiedMergeView, getChunks, getOriginalDoc, acceptChunk, rejectChunk, updateOriginalDoc,
} from "@codemirror/merge";
import { javascript } from "@codemirror/lang-javascript";
import { python } from "@codemirror/lang-python";
import { html } from "@codemirror/lang-html";
import { css } from "@codemirror/lang-css";
import { json } from "@codemirror/lang-json";
import { markdown } from "@codemirror/lang-markdown";
import { cpp } from "@codemirror/lang-cpp";
import { java } from "@codemirror/lang-java";
import { rust } from "@codemirror/lang-rust";
import { sql } from "@codemirror/lang-sql";
import { xml } from "@codemirror/lang-xml";
import { yaml } from "@codemirror/lang-yaml";
import { go } from "@codemirror/lang-go";

const LANGS = [
  [/\.(m|c)?jsx?$/i, () => javascript({ jsx: true })],
  [/\.(m|c)?tsx?$/i, () => javascript({ jsx: true, typescript: true })],
  [/\.(py|pyw|pyi)$/i, () => python()],
  [/\.(html?|vue|svelte)$/i, () => html()],
  [/\.(css|scss|less)$/i, () => css()],
  [/\.(json|jsonc|ipynb)$/i, () => json()],
  [/\.(md|markdown|mdx)$/i, () => markdown()],
  [/\.(c|h|cc|cpp|cxx|hpp|hh|ino)$/i, () => cpp()],
  [/\.(java|kt|kts|scala)$/i, () => java()],
  [/\.rs$/i, () => rust()],
  [/\.sql$/i, () => sql()],
  [/\.(xml|svg|xsd|xsl|csproj|plist)$/i, () => xml()],
  [/\.(ya?ml)$/i, () => yaml()],
  [/\.go$/i, () => go()],
];

function languageFor(name) {
  for (const [re, make] of LANGS) if (re.test(name)) return make();
  return [];
}

window.CM = {
  EditorView, EditorState, Compartment, keymap, basicSetup, indentWithTab, oneDark,
  unifiedMergeView, getChunks, getOriginalDoc, acceptChunk, rejectChunk, updateOriginalDoc,
  languageFor,
};
