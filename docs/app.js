import * as ort from "./vendor/ort.wasm.min.mjs";
import { SIZE, calibrate, colourSpread, decide, preprocess } from "./preprocess.js";

ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL("./vendor/", import.meta.url).href;

const T = {
  en: {
    ready: "Choose an X-ray", readyD: "The answer will appear here.", loading: "Loading the model",
    loadingD: "About 25 MB, once.", working: "Analysing", failed: "The model could not be loaded",
    failedD: "Check your connection and reload the page.",
    pneumonia_pattern: "Pneumonia pattern found", no_pneumonia_pattern: "No pneumonia pattern found",
    uncertain: "Not sure about this one", rejected: "This image was not analysed",
    p: "Estimated probability: {p}%.", uncertainD: "The estimate is {p}%, which is too close to call. A radiologist should read it.",
    too_small: "It is smaller than 150 pixels on one side.", not_greyscale: "It is a colour picture, not an X-ray.",
    not_like_training_images: "It does not look like the X-rays the model learned from.",
    unreadable: "The file could not be read. Use a JPEG or PNG image.",
    truth_normal: "Doctors' label for this example: normal.", truth_pneumonia: "Doctors' label for this example: pneumonia.",
    sample: "Example {n}", unsure: "Answered \"not sure\"", unsureD: "Left for a radiologist to read", sens: "Pneumonia cases caught", spec: "Normal cases cleared", ci: "95% interval {a} to {b}",
  },
  ar: {
    title: "هل في الأشعة دي علامات التهاب رئوي؟", lead: "اختار مثال أو افتح صورة أشعة. التحليل بيحصل على جهازك، والصورة مابتترفعش لأي مكان.",
    warn: "للبحث والتعلم فقط. الموديل اتدرب على أطفال من سنة لخمس سنين من مستشفى واحد، وماينفعش يشخّص أي حد.",
    code: "الكود", empty: "اسحب صورة الأشعة هنا", map: "وضّح الأماكن اللي أثرت على الإجابة", low: "مفيش علامات", high: "علامات التهاب", mid: "مش متأكد",
    made: "بناه محمد شرف في 2026 بمساعدة الذكاء الاصطناعي، تطويراً لمشروع تخرج جماعي من 2023.",
    examples: "أمثلة الموديل ماشافهاش وقت التدريب", open: "افتح صورة (JPEG أو PNG)", facts: "نتيجته على 308 صورة لمرضى جداد عليه",
    factsnote: "أول رقمين محسوبين على كل الصور، من غير اختيار \"مش متأكد\". الصور من نفس مستشفى التدريب. النتيجة في أماكن تانية أو على الكبار مش معروفة، وغالباً أقل.",
    credit: "الصور: Kermany, Zhang and Goldbaum (2018)، رخصة CC BY 4.0، بعد تصغيرها.",
    ready: "اختار صورة أشعة", readyD: "الإجابة هتظهر هنا.", loading: "بنحمّل الموديل", loadingD: "حوالي 25 ميجا، مرة واحدة.",
    working: "بنحلل الصورة", failed: "الموديل ماتحمّلش", failedD: "راجع الإنترنت وحمّل الصفحة تاني.",
    pneumonia_pattern: "فيه علامات التهاب رئوي", no_pneumonia_pattern: "مفيش علامات التهاب رئوي",
    uncertain: "مش متأكد من الصورة دي", rejected: "الصورة دي ماتحللتش",
    p: "الاحتمال التقديري: {p}%.", uncertainD: "الاحتمال {p}%، ومش كفاية للحسم. لازم دكتور أشعة يشوفها.",
    too_small: "الصورة أصغر من 150 بكسل.", not_greyscale: "دي صورة ملونة مش أشعة.",
    not_like_training_images: "الصورة مش شبه الأشعة اللي الموديل اتعلم منها.", unreadable: "الملف ماتفتحش. استخدم صورة JPEG أو PNG.",
    truth_normal: "تصنيف الأطباء للمثال ده: سليم.", truth_pneumonia: "تصنيف الأطباء للمثال ده: التهاب رئوي.",
    sample: "مثال {n}", unsure: "قال \"مش متأكد\"", unsureD: "متسابة لدكتور أشعة يقراها", sens: "حالات الالتهاب اللي اكتشفها", spec: "الحالات السليمة اللي عرفها", ci: "مدى الثقة 95%: من {a} إلى {b}",
  },
};
const $ = (id) => document.getElementById(id);
document.querySelectorAll("[data-t]").forEach((e) => { T.en[e.dataset.t] = e.textContent; });
let lang = "en", view = { key: "loading" }, policy, session, metrics, samples = [], current = null, job = 0;
const t = (k, v = {}) => Object.entries(v).reduce((s, [a, b]) => s.replace(`{${a}}`, b), T[lang][k] ?? T.en[k]);

function say(state) {
  view = state;
  const { key, p, reason, truth } = state;
  $("answer").dataset.label = key;
  $("verdict").textContent = t(key);
  const shown = p === undefined ? "" : p > 0.999 ? "99.9+" : p < 0.001 ? "0.1" : (p * 100).toFixed(p > 0.99 || p < 0.01 ? 1 : 0);
  $("detail").textContent = reason ? t(reason) : p !== undefined ? t(key === "uncertain" ? "uncertainD" : "p", { p: shown })
    : T.en[key + "D"] ? t(key + "D") : "";
  $("truth").textContent = truth ? t("truth_" + truth) : "";
  $("scale").hidden = p === undefined;
  if (p !== undefined) {
    $("pin").style.left = `${p * 100}%`;
    $("band").style.left = `${policy.negative_below * 100}%`;
    $("band").style.width = `${(policy.positive_from - policy.negative_below) * 100}%`;
  }
}

function translate() {
  document.documentElement.lang = lang;
  document.documentElement.dir = lang === "ar" ? "rtl" : "ltr";
  document.querySelectorAll("[data-t]").forEach((e) => { e.textContent = t(e.dataset.t); });
  $("lang").textContent = lang === "en" ? "العربية" : "English";
  $("lang").lang = lang === "en" ? "ar" : "en";
  document.querySelectorAll("#samples img").forEach((im, i) => { im.alt = t("sample", { n: i + 1 }); });
  say(view);
  if (metrics) numbers();
}

function numbers() {
  const pct = (v) => (v * 100).toFixed(1) + "%", r = metrics.decisions;
  const rows = [["sens", pct(r.sensitivity), r.sensitivity_ci95.map(pct)],
    ["spec", pct(r.specificity), r.specificity_ci95.map(pct)], ["unsure", pct(r.with_abstention.uncertain)]];
  $("numbers").replaceChildren(...rows.map(([k, v, c]) => {
    const box = document.createElement("div"), dt = document.createElement("dt"), dd = document.createElement("dd"), s = document.createElement("small");
    dt.textContent = t(k); s.textContent = c ? t("ci", { a: c[0], b: c[1] }) : t("unsureD"); dd.append(v, s); box.append(dt, dd);
    return box;
  }));
}

function draw() {
  if (!current) return;
  const c = $("view"), g = c.getContext("2d"), { bitmap, side, left, top, cam } = current;
  c.hidden = false; $("empty").hidden = true;
  g.globalAlpha = 1; g.imageSmoothingQuality = "high";
  g.drawImage(bitmap, left, top, side, side, 0, 0, 448, 448);
  $("mapbox").hidden = !cam;
  if (cam) { g.globalAlpha = $("alpha").value / 100; g.drawImage(cam, 0, 0, 448, 448); }
}

function heat(cam) {
  const c = new OffscreenCanvas(7, 7), g = c.getContext("2d"), im = g.createImageData(7, 7);
  const max = Math.max(...cam, 1e-6);
  cam.forEach((v, i) => im.data.set([255, 120, 0, Math.max(0, v / max) * 255], i * 4));
  g.putImageData(im, 0, 0);
  return c;
}

async function analyse(blob, truth) {
  const mine = ++job;
  current = null;
  say({ key: "working" });
  let bitmap;
  try {
    if (!["image/jpeg", "image/png"].includes(blob.type)) throw new Error("type");
    bitmap = await createImageBitmap(blob, { colorSpaceConversion: "none" });
  } catch { if (mine === job) { hide(); say({ key: "rejected", reason: "unreadable" }); } return; }
  const { width, height } = bitmap, side = Math.min(width, height);
  const scratch = new OffscreenCanvas(width, height), g = scratch.getContext("2d", { willReadFrequently: true });
  g.drawImage(bitmap, 0, 0);
  const rgba = g.getImageData(0, 0, width, height).data;
  const shown = { bitmap, side, left: (width - side) >> 1, top: (height - side) >> 1, cam: null };
  const reject = (reason) => { if (mine === job) { current = shown; draw(); say({ key: "rejected", reason, truth }); } };
  if (side < policy.min_side) return reject("too_small");
  if (colourSpread(rgba) > policy.max_colour_spread) return reject("not_greyscale");
  const input = new ort.Tensor("float32", preprocess(rgba, width, height), [1, SIZE, SIZE, 1]);
  const out = await (await session).run({ image: input });
  if (mine !== job) return;
  if (out.ood.data[0] > policy.max_ood) return reject("not_like_training_images");
  const p = calibrate(out.logit.data[0], policy);
  shown.cam = heat(Array.from(out.cam.data));
  current = shown;
  draw();
  say({ key: decide(p, policy), p, truth });
}

function hide() { $("view").hidden = true; $("empty").hidden = false; $("mapbox").hidden = true; }
function press(button) { document.querySelectorAll("#samples button").forEach((b) => b.setAttribute("aria-pressed", b === button)); }
const pick = (file) => { if (file && policy) { press(null); analyse(file); } };

$("file").addEventListener("change", (e) => { pick(e.target.files[0]); e.target.value = ""; });
$("alpha").addEventListener("input", draw);
$("lang").addEventListener("click", () => { lang = lang === "en" ? "ar" : "en"; translate(); });
for (const type of ["dragover", "dragleave", "drop"]) {
  document.addEventListener(type, (e) => {
    e.preventDefault();
    $("drop").classList.toggle("over", type === "dragover");
    if (type === "drop") pick(e.dataTransfer.files[0]);
  });
}

const json = async (u) => { const r = await fetch(u); if (!r.ok) throw new Error(u); return r.json(); };
say({ key: "loading" });
try {
  [policy, metrics, samples] = await Promise.all([json("model/policy.json"), json("metrics.json"), json("samples/index.json")]);
  numbers();
  samples.forEach((s, i) => {
    const b = document.createElement("button"), im = document.createElement("img");
    b.type = "button"; b.setAttribute("aria-pressed", "false"); im.src = `samples/${s.file}`; im.alt = t("sample", { n: i + 1 });
    b.append(im);
    b.addEventListener("click", async () => { press(b); analyse(await (await fetch(im.src)).blob(), s.truth); });
    $("samples").append(b);
  });
  session = ort.InferenceSession.create("model/chestxray.onnx", { executionProviders: ["wasm"] });
  await session;
  if (view.key === "loading") say({ key: "ready" });
} catch (e) { console.error(e); say({ key: "failed" }); }
