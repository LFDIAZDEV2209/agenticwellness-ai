// Ejecutar la función de Antares con dependencias de paciente exclusivamente sintéticas.
import { stripTypeScriptTypes } from "node:module";
import { readFileSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { runInNewContext } from "node:vm";

const [repo, hash] = process.argv.slice(2);
if (!/^[a-f0-9]{40}$/.test(hash)) throw Error("Hash no válido");
const raw = execFileSync("git", ["-C", repo, "show",
  hash + ":src/features/wellness/vita/sessionVocabulary.ts"], {encoding: "utf8"});
const code = stripTypeScriptTypes(raw.replace(/^import .*;$/gm,"").replace("export async","async"));
const byLang = JSON.parse(readFileSync(0, "utf8"));
const output = {};
for (const lang of ["es","en"]) {
  const treatments = byLang[lang].map(name=>({
    name, status:"active", startDate:"2026-01-01", productType:"medication"
  }));
  const context = {
    AbortController, setTimeout, clearTimeout, ApiError: class extends Error {},
    toLocalISODate: () => "2026-12-14",
    fetchMedicationCapabilities: async () => ({modules:{medications:{enabled:true,canView:true}}}),
    fetchMyMedications: async () => ({access:{enabled:true}, treatments}),
    lang
  };
  const words = await runInNewContext(code + '\nsessionVocabulary("synthetic",lang)',context);
  if (words.length>50 || byLang[lang].some(name=>!words.includes(name))) throw Error("Vocabulario incompleto");
  output[lang] = words;
}
process.stdout.write(JSON.stringify(output));
