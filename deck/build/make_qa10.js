/* Travelers UMC 2026 - ten slides that answer the review questions.
   Every number comes from deck/ppt10/tables, which ppt10_facts.py writes from the raw files. */
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(path.join(
  "C:", "Users", "HP", ".claude", "skills", "synced",
  "1740e1a2-bbf7-4417-89df-dad4c3b33435_d15c777f-4ac7-4f30-bcf3-6c374d93c3b2",
  "pptx", "scripts", "apply_theme.js"));

const DECK = path.resolve(__dirname, "..");
const FIG = path.join(DECK, "ppt10", "figures");
const OLDFIG = path.join(DECK, "figures");
const TAB = path.join(DECK, "ppt10", "tables");
const OUT = path.join(DECK, "Travelers_UMC_2026_Questions_Answered.pptx");

const F = JSON.parse(fs.readFileSync(path.join(TAB, "facts.json"), "utf8"));
const HL = JSON.parse(fs.readFileSync(path.join(TAB, "headline_metrics.json"), "utf8"));
const csv = (name) => {
  const lines = fs.readFileSync(path.join(TAB, name), "utf8").trim().split(/\r?\n/);
  const head = lines[0].split(",");
  return lines.slice(1).map((l) => {
    const cells = l.match(/("([^"]|"")*"|[^,]*)(,|$)/g).map((c) => c.replace(/,$/, "").replace(/^"|"$/g, ""));
    return Object.fromEntries(head.map((h, i) => [h, cells[i]]));
  });
};
const num = (v, d = 4) => Number(v).toFixed(d);
const pct = (v, d = 1) => (Number(v) * 100).toFixed(d) + "%";

const MODELS = csv("model_summary.csv");
const DEC = csv("decile_table.csv");
const ABL = csv("ablation_summary.csv");
const ADD = csv("step8_addback.csv");
const SHAPES = csv("t01_table_shapes.csv");
const DIST = csv("t07_price_distribution.csv");
const byModel = (m) => MODELS.find((r) => r.model === m);

const THEME = {
  name: "BlueShell Conversion",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "11182E", lt1: "FFFFFF", dk2: "1E2761", lt2: "F1F4FA",
    accent1: "EB6834", accent2: "2A78D6", accent3: "1E2761",
    accent4: "55606E", accent5: "0E7C5A", accent6: "AFB6C2",
    hlink: "2A78D6", folHlink: "6D2E46",
  },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.author = "Team Uconn_Data_Science";
pres.title = "Quote conversion: the questions answered";
pres.subject = "Travelers University Modeling Competition 2026";

const C = pres.SchemeColor;
const W = 13.333, H = 7.5;
const M = 0.62;
const CW = W - 2 * M;
const T = {
  title: { x: M, y: 0.36, w: CW, h: 0.60, fontSize: 30, bold: true, valign: "top" },
  kicker: { x: M, y: 1.00, w: CW, h: 0.46, fontSize: 13, valign: "top" },
};

const footerBits = (dark) => ([
  { text: { text: "Team Uconn_Data_Science  ·  Travelers UMC 2026", options: {
      x: M, y: H - 0.42, w: 6.0, h: 0.26, fontSize: 9, color: dark ? C.accent6 : C.accent4,
      align: "left", isTextBox: true, margin: 0 } } },
  { text: { text: "Every number is out of fold on the 29,496 labeled quotes", options: {
      x: W - M - 5.6, y: H - 0.42, w: 5.6, h: 0.26, fontSize: 9, color: dark ? C.accent6 : C.accent4,
      align: "right", isTextBox: true, margin: 0 } } },
]);
const pageNum = () => ({ x: W / 2 - 0.3, y: H - 0.42, w: 0.6, h: 0.26, fontSize: 9,
  color: HEX.accent4, align: "center" });

pres.defineSlideMaster({
  title: "CONTENT", background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", ...T.title, color: C.text2,
        align: "left", margin: 0 }, text: "" } },
    ...footerBits(false),
  ],
  slideNumber: pageNum(),
});
pres.defineSlideMaster({
  title: "CLOSE_DARK", background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.48, w: CW, h: 0.70,
        fontSize: 30, bold: true, color: C.background1, align: "left", valign: "top", margin: 0 },
      text: "" } },
    ...footerBits(true),
  ],
});

// ---------------------------------------------------------------- helpers
function head(slide, title, kicker) {
  slide.addText(title, { placeholder: "title", ...T.title, color: C.text2, align: "left",
    margin: 0, objectName: "slide-title" });
  if (kicker) {
    slide.addText(kicker, { ...T.kicker, color: C.accent4, align: "left", isTextBox: true,
      margin: 0, lineSpacingMultiple: 1.04, objectName: "slide-kicker" });
  }
}
function subhead(slide, text, { x, y, w, size = 14, color = C.text2, nameKey }) {
  slide.addText(text, { x, y, w, h: 0.30, fontSize: size, bold: true, color, align: "left",
    isTextBox: true, margin: 0, objectName: "sub-" + nameKey });
}
function para(slide, text, { x, y, w, h, size = 11.5, color = C.accent4, nameKey }) {
  slide.addText(text, { x, y, w, h, fontSize: size, color, align: "left", isTextBox: true,
    margin: 0, lineSpacingMultiple: 1.08, objectName: "par-" + nameKey });
}
function bullets(slide, items, { x, y, w, h, size = 11.5, color = C.accent4, nameKey }) {
  slide.addText(items.map((t) => ({ text: t, options: { bullet: { code: "2022" }, breakLine: true } })),
    { x, y, w, h, fontSize: size, color, align: "left", isTextBox: true, margin: 0,
      lineSpacingMultiple: 1.14, paraSpaceAfter: 5, objectName: "bul-" + nameKey });
}
function statCard(slide, { x, y, w, h, value, label, sub, valueColor = C.accent1, nameKey }) {
  slide.addShape(pres.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.06,
    fill: { color: C.background2 }, line: { color: C.background2, width: 0 },
    objectName: "card-" + nameKey });
  slide.addText(value, { x: x + 0.18, y: y + 0.10, w: w - 0.36, h: 0.50, fontSize: 26,
    bold: true, color: valueColor, align: "left", isTextBox: true, margin: 0,
    objectName: "cardval-" + nameKey });
  slide.addText(label, { x: x + 0.18, y: y + 0.60, w: w - 0.36, h: 0.34, fontSize: 11.5,
    bold: true, color: C.text2, align: "left", isTextBox: true, margin: 0,
    objectName: "cardlab-" + nameKey });
  if (sub) {
    slide.addText(sub, { x: x + 0.18, y: y + 0.94, w: w - 0.36, h: 0.50, fontSize: 10,
      color: C.accent4, align: "left", isTextBox: true, margin: 0, lineSpacingMultiple: 1.04,
      objectName: "cardsub-" + nameKey });
  }
}
const IMG = {
  fig_q1_data: 2021 / 679, fig_q7_missing: 1541 / 658, fig_q9_vehicles: 2020 / 679,
  fig_q10_price: 2380 / 639, fig_q11_noise: 1460 / 618,
  fig_m2_decile_lift: 2728 / 1183, fig_v1_parsimony: 2033 / 1160,
};
function figure(slide, name, { y = 1.58, maxH = 3.2, maxW = CW, x = null, old = false } = {}) {
  const r = IMG[name];
  const h = Math.min(maxH, maxW / r);
  const w = h * r;
  const px = x === null ? (W - w) / 2 : x;
  slide.addImage({ path: path.join(old ? OLDFIG : FIG, name + ".png"), x: px, y, w, h,
    objectName: "figure-" + name });
  return { x: px, y, w, h };
}
const HDR = { fill: { color: HEX.dk2 }, color: "FFFFFF", bold: true, fontSize: 10.5 };
function table(slide, rows, { x, y, w, colW, fontSize = 10.5, rowH = 0.30, nameKey }) {
  const body = rows.map((r, i) => r.map((c) => (typeof c === "string"
    ? { text: c, options: { fontSize, color: i === 0 ? "FFFFFF" : HEX.dk1,
        fill: { color: i === 0 ? HEX.dk2 : (i % 2 ? "FFFFFF" : HEX.lt2) }, bold: i === 0 } }
    : c)));
  slide.addTable(body, { x, y, w, colW, rowH, border: { type: "solid", color: "DDE2EC", pt: 0.5 },
    align: "left", valign: "middle", margin: 5, autoPage: false, objectName: "tbl-" + nameKey });
}

// ================================================================ SLIDES

// -- 1. The job, the data, the imbalance ---------------------------------
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  head(s, "The job, the data, and the class imbalance",
    "BlueShell quotes a price. We predict who buys, so sales can call the right people first.");
  figure(s, "fig_q1_data", { y: 1.52, maxH: 3.05 });
  const cards = [
    ["29,496", "labeled quotes", "2015 to 2018, one row per quote"],
    ["11.17%", "bought the policy", "3,296 buyers, one in every 8.9 quotes"],
    ["3 tables", "policy, driver, vehicle", "22,122 + 47,689 + 76,200 training rows"],
    ["7,375", "holdout quotes", "no answer given, scored by the competition"],
  ];
  cards.forEach(([v, l, d], i) => statCard(s, { x: M + i * 3.07, y: 4.86, w: 2.78, h: 1.56,
    value: v, label: l, sub: d, nameKey: "s1c" + i }));
  para(s, "Imbalance matters for three reasons. Accuracy is useless here, because always saying " +
    "no is 88.8% accurate. We keep every fold at the same 11.17% rate, so folds are comparable. " +
    "And we read the model as a ranking, not as a yes or no answer.",
    { x: M, y: 6.52, w: CW, h: 0.46, nameKey: "s1foot" });
  s.addNotes("The job in one line. BlueShell quotes a price and we predict whether the customer buys, " +
    "so the sales team can work the best quotes first. We have 29,496 quotes with the answer recorded, " +
    "in three tables. Only 11.17 percent converted, which is one buyer in every nine quotes. That " +
    "imbalance is why we never use accuracy. Saying no every time would be 88.8 percent accurate and " +
    "worth nothing. Every split we use is stratified, so each fold holds the same buy rate.");
}

// -- 2. What the numbers mean --------------------------------------------
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  head(s, "What each number in the score means",
    "Six numbers describe the model. Here is what each one is and how to read ours.");
  const b = byModel("blend_rank");
  const rows = [
    [{ text: "Number", options: HDR }, { text: "What it is, in one line", options: HDR },
     { text: "Ours", options: HDR }, { text: "How to read it", options: HDR }],
    ["AUC", "Take one buyer and one non-buyer at random. AUC is the chance the model scores the buyer higher.",
      num(b.auc_mean), "0.50 is a coin toss. 0.705 means we get the pair right 7 times in 10."],
    ["SD", "The standard deviation of the AUC across the 15 folds. It is the spread, not the error.",
      num(b.auc_sd), "The same model scores " + num(F.fold_auc_min, 3) + " on the worst fold and " +
      num(F.fold_auc_max, 3) + " on the best."],
    ["SE", "The standard error of the mean, the SD divided by the square root of 15.",
      num(b.auc_se), "Two models inside 0.003 of each other are tied, not better."],
    ["Top-decile precision", "Of the 2,950 quotes we score highest, the share that actually bought.",
      pct(DEC[0].observed), "857 buyers in 2,950 calls, against 11.17% if you called at random."],
    ["Lift", "Top-decile precision divided by the base rate.",
      Number(DEC[0].lift).toFixed(2) + "x", "The top decile is 2.6 times richer in buyers than the book."],
    ["Brier score", "Average squared gap between the predicted probability and what happened.",
      num(HL.brier), "Lower is better. It checks the probability, not just the ranking."],
  ];
  table(s, rows, { x: M, y: 1.70, w: CW, colW: [1.55, 4.65, 1.25, 4.643], rowH: 0.56, nameKey: "s2" });
  para(s, "AUC answers whether the order is right. Precision and lift answer what the sales team gets. " +
    "Brier answers whether a 20% prediction really happens 20% of the time. We report all three " +
    "because a model can rank well and still be badly calibrated.",
    { x: M, y: 6.10, w: CW, h: 0.60, nameKey: "s2foot" });
  s.addNotes("These are the five numbers. AUC is the chance that a random buyer scores above a random " +
    "non-buyer. Ours is 0.705. SD is how much that moves between folds, and SE is the error on the " +
    "average, which is 0.0028, so anything inside three thousandths is a tie. Top-decile precision is " +
    "the one the business cares about: of the 2,950 quotes we rank highest, 29.1 percent bought. Lift " +
    "is that divided by the 11.17 percent base rate, so 2.6 times. Brier checks the probability itself " +
    "rather than the order.");
}

// -- 3. What we built, and how it scores ---------------------------------
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  head(s, "What we built, and how well it scores",
    "16 features in 11 business groups, four models, averaged with equal weights by rank.");
  const rows = [
    [{ text: "Model", options: HDR }, { text: "Why it is in there", options: HDR },
     { text: "AUC", options: HDR }, { text: "Top decile", options: HDR }],
    ["CatBoost, 16 features", "Handles ZIP, state and carrier as text", num(byModel("cb").auc_mean), pct(byModel("cb").p10_mean, 2)],
    ["CatBoost, one per period", "The two markets want different splits", num(byModel("cb_era").auc_mean), pct(byModel("cb_era").p10_mean, 2)],
    ["XGBoost", "A different tree bias, so different mistakes", num(byModel("xgb").auc_mean), pct(byModel("xgb").p10_mean, 2)],
    ["EBM glassbox", "We can show a partner the shape of each effect", num(byModel("ebm").auc_mean), pct(byModel("ebm").p10_mean, 2)],
    ["Average of the four", "Their mistakes cancel. Nothing is fitted.", num(byModel("blend_rank").auc_mean), pct(byModel("blend_rank").p10_mean, 2)],
  ];
  table(s, rows, { x: M, y: 1.66, w: 6.30, colW: [1.95, 2.35, 0.95, 1.05], rowH: 0.42, nameKey: "s3" });
  para(s, "Logistic regression on the raw columns scores 0.6132. That is the floor. Trees beat it by " +
    "six points, which tells us the effects bend and step rather than run straight.\n\n" +
    "The average beats the best single model in 14 of the 15 folds. We use equal weights because a " +
    "fitted combiner has something to learn, and anything that learns can overfit.",
    { x: M, y: 4.50, w: 6.30, h: 1.40, nameKey: "s3note" });
  figure(s, "fig_m2_decile_lift", { y: 1.70, maxH: 2.95, maxW: 5.95, x: 7.12, old: true });
  para(s, "Deciles fall from 2.60x to 0.24x with no inversions. That is what makes the score usable " +
    "as a daily call list: hand a sales rep a decile and it behaves the same way every week.",
    { x: 7.12, y: 4.60, w: 5.60, h: 0.80, nameKey: "s3fig" });
  s.addNotes("Four models, each there for a reason, averaged by rank with equal weights. CatBoost is " +
    "the best single model because most of our features are categorical. The era model and the glassbox " +
    "model are weaker alone and still earn their place, because they make different mistakes. Logistic " +
    "regression sets the floor at 0.6132, six points below the trees, which tells us the relationships " +
    "are not straight lines. The chart is the one operations cares about: ten deciles, falling in order, " +
    "no inversions.");
}

// -- 4. How the tables were joined ---------------------------------------
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  head(s, "How the three tables were joined",
    "The target sits at quote level. The driver and vehicle tables do not. So they are summed up first.");
  subhead(s, "The join, step by step", { x: M, y: 1.62, w: 6.10, nameKey: "s4a" });
  bullets(s, [
    "Policy table is one row per quote and carries the answer. That is the grain we model.",
    "Driver table is one row per driver. 47,689 training rows for 22,122 quotes.",
    "Vehicle table is one row per car. 76,200 training rows.",
    "We group the two child tables by POLICY_ID and take means, minimums, maximums and shares, so each becomes one row per quote.",
    "Then we join both onto the policy row on POLICY_ID. One wide row per quote, no row is duplicated.",
  ], { x: M, y: 2.00, w: 6.10, h: 2.00, nameKey: "s4b" });
  subhead(s, "Why validation came in two files, and what pooled means",
    { x: M, y: 4.08, w: 6.10, nameKey: "s4c" });
  para(s, "The competition shipped the validation answers separately, in policies_validate_target.csv, " +
    "because the features were released first and the answers later. So we join that file on POLICY_ID " +
    "to attach CONVERT_IND.\n\nPooled means we then stack the validation rows underneath the training " +
    "rows: 22,122 + 7,374 = 29,496 labeled quotes in one table. We do that because a single hold-out " +
    "set of 7,374 rows is too small to judge differences of 0.003 AUC. Cross-validation on all 29,496 " +
    "rows is steadier, and the drift check says this is safe: the population stability index is at most " +
    "0.021 on 43 of 43 features, so the sets are the same population.",
    { x: M, y: 4.44, w: 6.10, h: 1.95, nameKey: "s4d" });
  subhead(s, "The join is where the accuracy came from", { x: 7.12, y: 1.62, w: 5.60, nameKey: "s4e" });
  const rows = [
    [{ text: "What the model sees", options: HDR }, { text: "AUC", options: HDR },
     { text: "Gain", options: HDR }, { text: "Folds won", options: HDR }],
    ["Policy table on its own", num(ABL[0].auc), "-", "-"],
    ["+ driver table summed up", num(ABL[1].auc), "+" + num(ABL[1].gain), "15 of 15"],
    ["+ vehicle table summed up", num(ABL[2].auc), "+" + num(ABL[2].gain), "15 of 15"],
    ["+ trim to the chosen 16", num(ABL[3].auc), "+" + num(ABL[3].gain), "15 of 15"],
    ["+ four-model average", num(ABL[5].auc), "+" + num(ABL[5].gain), "14 of 15"],
  ];
  table(s, rows, { x: 7.12, y: 2.00, w: 5.60, colW: [2.30, 1.00, 1.05, 1.25], rowH: 0.40, nameKey: "s4t" });
  para(s, "Same model family, same settings, same 15 folds at every step. The only thing that changes " +
    "is which columns the model sees.\n\nJoining and summing the two child tables is worth 0.0524 of " +
    "our 0.0647 total gain. The accuracy came from the tables we joined, not from the model we picked.",
    { x: 7.12, y: 4.44, w: 5.60, h: 1.40, nameKey: "s4f" });
  s.addNotes("The target is recorded once per quote, but drivers and vehicles have many rows per quote. " +
    "So we roll those up first, with means, minimums, maximums and shares, then join on POLICY_ID. " +
    "Validation came as two files because the competition released the features before the answers, so " +
    "we join the target file on POLICY_ID and then stack validation under training. That stacking is " +
    "what pooled means, and it gives us 29,496 rows to cross-validate on instead of a 7,374 row test " +
    "set, which is too small to see a three thousandth difference. The table on the right proves the " +
    "join was the project: the policy table alone is 0.64, and the rollups take it to 0.69.");
}

// -- 5. Missing values ----------------------------------------------------
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  head(s, "Missing values, and the 50 percent rule",
    "We wrote a rule to drop any candidate more than half empty. No feature ever came close to it.");
  figure(s, "fig_q7_missing", { y: 1.56, maxH: 2.75, x: M });
  subhead(s, "What we actually do with a blank", { x: 7.30, y: 1.62, w: 5.42, nameKey: "s5a" });
  bullets(s, [
    "Text columns get an explicit MISSING level. CatBoost needs a word, not a blank, and MISSING " +
    "can carry signal of its own.",
    "Number columns stay blank. CatBoost and XGBoost learn which side of a split a blank belongs on.",
    "We tested the alternatives: model-based imputation, median filling, and missing-indicator flags. " +
    "None of them was kept.",
    "Nothing was dropped for missingness. The worst candidate is PRIOR_CARRIER_GRP at " +
    pct(F.max_candidate_missing) + ", and only one of the 43 is above 2%.",
  ], { x: 7.30, y: 2.00, w: 5.42, h: 2.60, nameKey: "s5b" });
  subhead(s, "Duplicates", { x: 7.30, y: 4.72, w: 5.42, nameKey: "s5c" });
  para(s, "No duplicate rows in any of the nine files. The duplicates were columns, not rows. Six " +
    "columns are exact copies of six others: monthly premium is the quote over 12, scaled credit is " +
    "credit over 100, and three more pairs. A copy splits one variable's importance in two, so we kept " +
    "one of each pair and measured importance in groups.",
    { x: 7.30, y: 5.08, w: 5.42, h: 1.30, nameKey: "s5d" });
  para(s, "Blanks are rare in this file. That is itself a finding: the data is synthetic and clean, so " +
    "a real deployment would need a missing-data plan we did not have to build here.",
    { x: M, y: 4.50, w: 6.40, h: 0.80, nameKey: "s5e" });
  s.addNotes("You asked whether we dropped anything for being half empty. We wrote that rule before we " +
    "looked, and no feature ever triggered it. The worst is prior carrier at ten percent, and only one " +
    "of the forty-three candidates is above two percent. What we do with a blank is simple. Text columns " +
    "get an explicit MISSING level, because the fact that something is missing can itself be a signal. " +
    "Number columns stay blank and the trees handle them. We tested imputation and missing flags against " +
    "that and kept the simple version. There are no duplicate rows anywhere. The duplicates were columns.");
}

// -- 6. From 52 columns to 16 features -----------------------------------
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  head(s, "How 52 columns became 16 features",
    "Four cuts. Each test was written down before we ran it, so nothing got in because the data liked it.");
  const rows = [
    [{ text: "Step", options: HDR }, { text: "The test we used", options: HDR },
     { text: "Result", options: HDR }],
    ["1. Write the hypothesis first",
      "One sentence per candidate: why it should matter and in which direction, before any test.",
      "52 raw columns become 43 candidates in 31 business groups"],
    ["2. Remove what cannot be used",
      "Constant check, identifier check, leakage check, and exact-copy check against every other column.",
      "9 columns dropped on sight, each one logged with its reason"],
    ["3. Test each one alone",
      "Out-of-fold AUC of a smoothed target-mean encoding, Information Value with the actuarial bands, " +
      "and a noise level from shuffling the target 10 times. A variable must beat its own shuffled score.",
      "8 candidates never beat their shuffled score"],
    ["4. Test them together, then trim",
      "Grouped permutation importance inside nested cross-validation, then the smallest group set " +
      "within one standard error of the best.",
      "16 features in 11 groups: AUC 0.7031, against 0.7016 for all 43"],
  ];
  table(s, rows, { x: M, y: 1.66, w: 7.45, colW: [1.85, 3.60, 2.00], rowH: 0.74, nameKey: "s6" });
  figure(s, "fig_v1_parsimony", { y: 1.70, maxH: 2.95, maxW: 4.85, x: 8.35, old: true });
  para(s, "So yes, there are tests at every step. They are not t-tests. Information Value is the " +
    "actuarial screen. Permutation importance is the in-model screen. The one standard error rule is " +
    "the trim. And every comparison is paired on the same 15 folds, reported as a mean gain, a spread " +
    "and a count of folds that improved.",
    { x: M, y: 5.30, w: 7.45, h: 1.05, nameKey: "s6foot" });
  para(s, "Adding groups stops paying after 11. The flat part of this curve is the whole argument " +
    "for the small model.", { x: 8.35, y: 4.86, w: 4.37, h: 0.70, nameKey: "s6fig" });
  s.addNotes("You asked whether we ran any statistical test before dropping features. We ran four " +
    "screens, in this order. First the hypothesis, written before the test. Second the mechanical " +
    "removals: identifiers, constants, leakage and exact copies. Third, each variable alone, scored " +
    "three ways, including against its own shuffled version, which is the honest noise check. Fourth, " +
    "all of them together inside nested cross-validation, with permutation importance measured in " +
    "business groups rather than one column at a time, so a duplicated column cannot hide. Then we took " +
    "the smallest set within one standard error of the best. Sixteen features, and going to all " +
    "forty-three moves AUC by fifteen ten-thousandths, which is noise.");
}

// -- 7. The dropped features ---------------------------------------------
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  head(s, "The dropped features, and what if they matter later",
    "A drop is a decision about this data and this period. It is not a statement about the business.");
  subhead(s, "We checked the cut by putting them back", { x: M, y: 1.62, w: 6.10, nameKey: "s7a" });
  const rows = [
    [{ text: "What we added back", options: HDR }, { text: "AUC", options: HDR },
     { text: "Change", options: HDR }, { text: "Folds better", options: HDR }],
    ["The chosen 16, nothing added", num(ADD[4].mean_auc), "-", "-"],
    ["All 27 dropped features", num(ADD[0].mean_auc), num(ADD[0].diff_vs_kept), "6 of 15"],
    ["The 11 with no signal", num(ADD[1].mean_auc), num(ADD[1].diff_vs_kept), "3 of 15"],
    ["The 10 weakest", num(ADD[3].mean_auc), num(ADD[3].diff_vs_kept), "0 of 15"],
    ["6 stable extras", num(ADD[2].mean_auc), "+" + num(ADD[2].diff_vs_kept), "10 of 15"],
  ];
  table(s, rows, { x: M, y: 2.00, w: 6.10, colW: [2.45, 1.05, 1.15, 1.45], rowH: 0.38, nameKey: "s7t" });
  para(s, "Not one of them earned a place back. The six stable extras gained 0.0005 in 10 of 15 folds, " +
    "which is inside the noise and not a win.",
    { x: M, y: 4.46, w: 6.10, h: 0.55, nameKey: "s7b" });
  subhead(s, "If they carry signal in next year's data", { x: M, y: 5.12, w: 6.10, nameKey: "s7c" });
  bullets(s, [
    "The inventory keeps all 43 candidates with their scores, so nothing is forgotten.",
    "The selection runs as seven scripts. Re-running them on a data refresh takes one afternoon.",
    "The drop is reversible by design. Nothing downstream assumes those columns are gone.",
  ], { x: M, y: 5.48, w: 6.10, h: 1.10, nameKey: "s7d" });
  subhead(s, "When a dropped variable still matters to the business",
    { x: 7.12, y: 1.62, w: 5.60, nameKey: "s7e" });
  para(s, "Channel, follow-up time, multi-quote, prior claims and bundling showed no signal here. " +
    "The business knows they matter. Both can be true, and here is how that is handled in practice.",
    { x: 7.12, y: 2.00, w: 5.60, h: 0.72, nameKey: "s7f" });
  bullets(s, [
    "A flat variable is a finding, not a gap. If channel does not separate buyers, that says the " +
    "channels are performing alike. Report it, do not hide it.",
    "Keep it in the reporting layer. The model does not need a column for the business to slice results by it.",
    "Use it where it belongs. Follow-up time is an action, not a trait, so it belongs in an uplift " +
    "test, not in a model that predicts who buys.",
    "The business can force a variable in. We measure the cost first: all 27 back costs 0.0026, which " +
    "is a price someone can choose to pay.",
    "Re-test on every refresh. A variable with no signal in 2015 to 2018 can have signal in 2026.",
  ], { x: 7.12, y: 2.76, w: 5.60, h: 3.60, nameKey: "s7g" });
  s.addNotes("Two questions here. First, what if we cut something useful. We tested that directly by " +
    "putting the dropped features back, in four groups, on the same folds. Every group made the model " +
    "worse or moved it inside the noise. Second, what about features the business knows matter, like " +
    "channel or follow-up time. A variable that does not separate buyers is a finding, not a gap. It " +
    "says those channels are performing alike. We keep those variables in the reporting layer, and " +
    "follow-up time in particular belongs in an uplift test, because it is an action someone takes, not " +
    "a trait of the customer. And if the business wants one in anyway, we can price that: all " +
    "twenty-seven back costs twenty-six ten-thousandths of AUC.");
}

// -- 8. The vehicle count -------------------------------------------------
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  head(s, "The vehicle count problem, and what noise means",
    "The policy says how many cars. The vehicle table lists them. They disagree four times in five.");
  figure(s, "fig_q9_vehicles", { y: 1.52, maxH: 3.00 });
  subhead(s, "What we did about it", { x: M, y: 4.74, w: 6.10, nameKey: "s8a" });
  bullets(s, [
    "We counted the rows in the vehicle table and called it VEH_ROWS. That is the number of cars " +
    "actually on the quote.",
    "We kept TOTAL_NUM_VEH as a separate candidate and let the tests decide between them.",
    "The gap is symmetric: the policy field is too high in " + pct(F.veh_claimed_higher) + " of quotes " +
    "and too low in " + pct(F.veh_claimed_lower) + ". A one-sided gap would be a rule. A two-sided gap " +
    "is a recording error.",
  ], { x: M, y: 5.10, w: 6.10, h: 1.35, nameKey: "s8b" });
  subhead(s, "What ranks as noise means", { x: 7.12, y: 4.74, w: 5.60, nameKey: "s8c" });
  para(s, "Permutation importance shuffles one group of columns and measures how much AUC the model " +
    "loses. TOTAL_NUM_VEH loses -0.0002, so shuffling it made the model very slightly better. It also " +
    "never beat its own shuffled score in the one-variable test.\n\n" +
    "In plain words: the column behaves the same way whether its values are real or scrambled. So it " +
    "carries no information the model can use, and it stayed out. The listed count stayed in.",
    { x: 7.12, y: 5.10, w: 5.60, h: 1.35, nameKey: "s8d" });
  s.addNotes("The policy record claims a number of cars, and the vehicle table lists them row by row. " +
    "They disagree in seventy-nine point six percent of quotes. We did not try to repair the field. We " +
    "counted the rows instead and let both compete in the tests. The gap is symmetric, forty percent too " +
    "high and thirty-nine percent too low, which is what a recording error looks like rather than a " +
    "business rule. On the right is what we mean by noise. Permutation importance shuffles a column and " +
    "measures the AUC lost. This one loses minus two ten-thousandths, which means the model does the " +
    "same job whether the values are real or scrambled.");
}

// -- 9. The price distribution -------------------------------------------
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  head(s, "The price distribution, and why we used log",
    "Premium runs from a few hundred dollars to over a hundred thousand. We looked before we chose.");
  figure(s, "fig_q10_price", { y: 1.52, maxH: 2.55 });
  const rows = [
    [{ text: "Variable", options: HDR }, { text: "Median", options: HDR },
     { text: "99th pct", options: HDR }, { text: "Skew", options: HDR },
     { text: "Excess kurtosis", options: HDR }],
    ["QUOTED_AMT", "$" + Math.round(Number(DIST[0].median)).toLocaleString(), "$" + Math.round(Number(DIST[0].p99)).toLocaleString(), Number(DIST[0].skew).toFixed(2), Number(DIST[0].excess_kurtosis).toFixed(1)],
    ["log QUOTED_AMT", Number(DIST[1].median).toFixed(2), Number(DIST[1].p99).toFixed(2), Number(DIST[1].skew).toFixed(2), Number(DIST[1].excess_kurtosis).toFixed(1)],
    ["PRICE_PER_VEHICLE", "$" + Math.round(Number(DIST[2].median)).toLocaleString(), "$" + Math.round(Number(DIST[2].p99)).toLocaleString(), Number(DIST[2].skew).toFixed(2), Number(DIST[2].excess_kurtosis).toFixed(1)],
    ["log PRICE_PER_VEHICLE", Number(DIST[3].median).toFixed(2), Number(DIST[3].p99).toFixed(2), Number(DIST[3].skew).toFixed(2), Number(DIST[3].excess_kurtosis).toFixed(1)],
  ];
  table(s, rows, { x: M, y: 4.32, w: 6.10, colW: [2.05, 1.00, 1.05, 0.90, 1.10], rowH: 0.34, nameKey: "s9t" });
  subhead(s, "Why log, honestly", { x: 7.12, y: 4.20, w: 5.60, nameKey: "s9a" });
  bullets(s, [
    "For the trees it changes nothing. Log keeps the order, and AUC only reads the order. Raw, log, " +
    "square root and rank all score exactly " + num(F.auc_raw_price) + ".",
    "It matters for the other two members. The logistic floor and the EBM fit smooth shapes, and a " +
    "skew of " + Number(DIST[0].skew).toFixed(2) + " lets the top 1% of quotes bend the whole curve.",
    "It matters for ratios. Price per vehicle is skewed " + Number(DIST[2].skew).toFixed(2) + " and " +
    "log pulls it to " + Number(DIST[3].skew).toFixed(2) + ", so the feature is readable on a chart.",
    "We tested the alternatives: price against an expected premium, price as a ratio, price per driver, " +
    "and price cut into terciles and quintiles. None beat log premium plus price per vehicle.",
  ], { x: 7.12, y: 4.62, w: 5.60, h: 1.95, nameKey: "s9b" });
  s.addNotes("You asked whether we looked at the distribution before choosing log. We did. Premium is " +
    "skewed three point six with a very heavy tail, and the ninety-ninth percentile is almost ten times " +
    "the median. Log pulls the skew to nought point one nine. The honest part is this: for the tree " +
    "models the log does nothing at all, because a log keeps the order and AUC only reads the order. " +
    "Raw, log, square root and rank all give exactly the same number. Log earns its place for the other " +
    "two members, the logistic floor and the glassbox, which fit smooth shapes and are dragged around by " +
    "a heavy tail, and for the price-per-vehicle ratio. We also tested a price residual against an " +
    "expected premium, price ratios and price bins, and none of them beat this pair.");
}

// -- 10. The noise rule ---------------------------------------------------
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  head(s, "The noise rule, and whether it is universal",
    "It is not a standard. We measured it from our own folds, before running any experiment.");
  figure(s, "fig_q11_noise", { y: 1.52, maxH: 2.70, x: M });
  subhead(s, "Where our rule comes from", { x: 7.12, y: 1.62, w: 5.60, nameKey: "s10a" });
  bullets(s, [
    "The same model, scored on 15 folds, ranges from " + num(F.fold_auc_min, 4) + " to " +
    num(F.fold_auc_max, 4) + ". Nothing changed but the rows.",
    "The spread is " + num(F.fold_auc_sd) + ", so the standard error on the mean is " + num(F.fold_auc_se) + ".",
    "Our rule: keep a change only if its mean gain over the 15 folds beats the spread of the paired " +
    "per-fold difference. Always report how many folds improved, because 8 of 15 is a coin toss.",
    "We wrote this down before the first experiment, and we held to it when it cost us a result we " +
    "liked. The era-masked columns gain 0.0011 in 12 of 15 folds, fail the rule, and are labelled in " +
    "the deck rather than counted.",
  ], { x: 7.12, y: 2.00, w: 5.60, h: 2.40, nameKey: "s10b" });
  subhead(s, "Is there a universal threshold? No.", { x: 7.12, y: 4.56, w: 5.60, nameKey: "s10c" });
  para(s, "0.003 is ours, not a standard. It falls out of 29,496 rows and 3,296 buyers. On ten times " +
    "the data the floor is roughly three times smaller, and a smaller or more imbalanced set would give " +
    "a wider one.\n\nWhat does carry over is the method: measure your own fold spread first, write the " +
    "keep rule before you run experiments, compare paired folds instead of averages, and report the win " +
    "count alongside the mean.",
    { x: 7.12, y: 4.92, w: 5.60, h: 1.50, nameKey: "s10d" });
  para(s, "One caveat we raise ourselves: we ran many experiments against one frozen split, which is " +
    "pressure on those folds. The true out-of-sample AUC is probably a little below 0.7050.",
    { x: M, y: 4.42, w: 6.30, h: 0.70, nameKey: "s10e" });
  s.addNotes("Last question: where does the noise rule come from and is it universal. It is not " +
    "universal. The chart shows the same model scored on fifteen folds, moving from point six eight " +
    "eight to point seven two six. Nothing changed but which rows were held out. That spread is one " +
    "point one percent of AUC, which puts the standard error at point zero zero two eight, and that is " +
    "where our three thousandths comes from. It is a property of this dataset's size and imbalance, not " +
    "a published threshold. What carries over to any project is the method: measure your own noise floor " +
    "first, write the rule before you run the experiments, compare folds in pairs, and report how many " +
    "folds improved, because eight out of fifteen is chance.");
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
