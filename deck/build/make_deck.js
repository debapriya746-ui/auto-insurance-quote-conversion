/* Travelers UMC 2026 - BlueShell quote conversion. Final results deck. */
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(path.join(
  "C:", "Users", "HP", ".claude", "skills", "synced",
  "1740e1a2-bbf7-4417-89df-dad4c3b33435_d15c777f-4ac7-4f30-bcf3-6c374d93c3b2",
  "pptx", "scripts", "apply_theme.js"));

const FIG = path.resolve(__dirname, "..", "figures");
const OUT = path.resolve(__dirname, "..", "Travelers_UMC_2026_Quote_Conversion.pptx");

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
pres.layout = "LAYOUT_WIDE";            // 13.333 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.author = "Team Uconn_Data_Science";
pres.title = "Predicting Auto Quote Conversion";
pres.subject = "Travelers University Modeling Competition 2026";

const C = pres.SchemeColor;
const W = 13.333, H = 7.5;
const M = 0.62;                          // side margin
const CW = W - 2 * M;                    // content width 12.093

// Title geometry is enforced by head(), not inherited, so every content slide
// puts its title in exactly the same place.
const T = {
  title:  { x: M, y: 0.36, w: CW, h: 0.60, fontSize: 30, bold: true, valign: "top" },
  kicker: { x: M, y: 1.00, w: CW, h: 0.46, fontSize: 13, valign: "top" },
};

// ---------------------------------------------------------------- layouts
const footerBits = (dark) => ([
  { text: { text: "Team Uconn_Data_Science  ·  Travelers UMC 2026", options: {
      x: M, y: H - 0.42, w: 6.0, h: 0.26, fontSize: 9, color: dark ? C.accent6 : C.accent4,
      align: "left", isTextBox: true, margin: 0 } } },
  { text: { text: "Out-of-fold results on 29,496 labeled quotes", options: {
      x: W - M - 5.6, y: H - 0.42, w: 5.6, h: 0.26, fontSize: 9, color: dark ? C.accent6 : C.accent4,
      align: "right", isTextBox: true, margin: 0 } } },
]);
const pageNum = () => ({ x: W / 2 - 0.3, y: H - 0.42, w: 0.6, h: 0.26, fontSize: 9,
  color: HEX.accent4, align: "center" });

pres.defineSlideMaster({
  title: "TITLE_DARK", background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 1.82, w: CW, h: 0.92,
        fontSize: 46, bold: true, color: C.background1, align: "left", valign: "top", margin: 0 },
      text: "" } },
  ],
});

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
  title: "FIGURE", background: { color: C.background1 },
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
/** Title + kicker for CONTENT / FIGURE slides. */
function head(slide, title, kicker) {
  slide.addText(title, { placeholder: "title", ...T.title, color: C.text2, align: "left",
    margin: 0, objectName: "slide-title" });
  if (kicker) {
    slide.addText(kicker, { ...T.kicker, color: C.accent4, align: "left", isTextBox: true,
      margin: 0, lineSpacingMultiple: 1.04, objectName: "slide-kicker" });
  }
}

/** A left-aligned sub-header inside a slide body. */
function subhead(slide, text, { x, y, w, size = 14.5, color = C.text2, nameKey }) {
  slide.addText(text, { x, y, w, h: 0.32, fontSize: size, bold: true, color, align: "left",
    isTextBox: true, margin: 0, objectName: `sub-${nameKey}` });
}

/** Plain paragraph inside a slide body. */
function para(slide, text, { x, y, w, h, size = 11.5, color = C.accent4, nameKey }) {
  slide.addText(text, { x, y, w, h, fontSize: size, color, align: "left", isTextBox: true,
    margin: 0, lineSpacingMultiple: 1.06, objectName: `par-${nameKey}` });
}

const IMG = {                              // width / height of every figure
  fig_m1_method_ladder: 2702 / 1153, fig_m2_decile_lift: 2728 / 1183,
  fig_m3_calibration_roc: 2660 / 1131, fig_v1_parsimony: 2033 / 1160,
  fig_v2_group_importance: 2058 / 1453, fig_v3_era_regime: 2637 / 1130,
  fig_e1_importance: 3216 / 1542, fig_e2_regime_evidence: 2691 / 1159,
  fig_e3_pdp_era: 2691 / 1158, fig02_channel: 1784 / 965,
  fig03b_quote_volume: 1716 / 730,
};

/** Place a figure fitted to the band, centred unless x is given. */
function figure(slide, name, { y = 1.58, maxH = 4.26, maxW = CW, x = null } = {}) {
  const r = IMG[name];
  const h = Math.min(maxH, maxW / r);
  const w = h * r;
  const px = x === null ? (W - w) / 2 : x;
  slide.addImage({ path: path.join(FIG, `${name}.png`), x: px, y, w, h,
    objectName: `figure-${name}` });
  return { x: px, y, w, h };
}

/** Stat card: big number + label on a tinted panel. */
function statCard(slide, { x, y, w, h, value, label, sub, valueColor = C.accent1, nameKey }) {
  slide.addShape(pres.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.06,
    fill: { color: C.background2 }, line: { color: C.background2, width: 0 },
    objectName: `card-${nameKey}` });
  slide.addText(value, { x: x + 0.22, y: y + 0.14, w: w - 0.44, h: 0.62, fontSize: 34,
    bold: true, color: valueColor, align: "left", isTextBox: true, margin: 0,
    objectName: `cardval-${nameKey}` });
  slide.addText(label, { x: x + 0.22, y: y + 0.80, w: w - 0.44, h: 0.44, fontSize: 12,
    bold: true, color: C.text2, align: "left", isTextBox: true, margin: 0,
    objectName: `cardlab-${nameKey}` });
  if (sub) {
    slide.addText(sub, { x: x + 0.22, y: y + 1.26, w: w - 0.44, h: 0.56, fontSize: 10.5,
      color: C.accent4, align: "left", isTextBox: true, margin: 0, lineSpacingMultiple: 1.04,
      objectName: `cardsub-${nameKey}` });
  }
}

/** Numbered step chip for the pipeline slide. */
function stepChip(slide, { x, y, w, n, headText, body, nameKey }) {
  slide.addShape(pres.ShapeType.ellipse, { x, y, w: 0.46, h: 0.46, fill: { color: C.text2 },
    line: { color: C.text2, width: 0 }, objectName: `stepdot-${nameKey}` });
  slide.addText(String(n), { x, y: y + 0.045, w: 0.46, h: 0.37, fontSize: 15, bold: true,
    color: C.background1, align: "center", isTextBox: true, margin: 0,
    objectName: `stepnum-${nameKey}` });
  slide.addText(headText, { x: x + 0.62, y: y - 0.02, w: w - 0.62, h: 0.32, fontSize: 14.5,
    bold: true, color: C.text2, align: "left", isTextBox: true, margin: 0,
    objectName: `stephead-${nameKey}` });
  slide.addText(body, { x: x + 0.62, y: y + 0.30, w: w - 0.62, h: 0.80, fontSize: 11.5,
    color: C.accent4, align: "left", isTextBox: true, margin: 0, lineSpacingMultiple: 1.05,
    objectName: `stepbody-${nameKey}` });
}

/** Finding row: orange numeral, bold claim, evidence line. */
function findingRow(slide, { x, y, w, n, claim, evidence, evH = 0.52, nameKey }) {
  slide.addText(String(n), { x, y: y - 0.04, w: 0.42, h: 0.42, fontSize: 24, bold: true,
    color: C.accent1, align: "left", isTextBox: true, margin: 0, objectName: `fnum-${nameKey}` });
  slide.addText(claim, { x: x + 0.44, y, w: w - 0.44, h: 0.3, fontSize: 14.5, bold: true,
    color: C.text2, align: "left", isTextBox: true, margin: 0, objectName: `fclaim-${nameKey}` });
  slide.addText(evidence, { x: x + 0.44, y: y + 0.30, w: w - 0.44, h: evH, fontSize: 11.5,
    color: C.accent4, align: "left", isTextBox: true, margin: 0, lineSpacingMultiple: 1.06,
    objectName: `fev-${nameKey}` });
}

/** Label + value rows for dense statistics. */
function factList(slide, { x, y, w, rows, labelW = 2.5, fontSize = 11.5, rowH = 0.305, nameKey }) {
  rows.forEach((r, i) => {
    const yy = y + i * rowH;
    slide.addText(r[0], { x, y: yy, w: labelW, h: rowH, fontSize, bold: true, color: C.text2,
      align: "left", isTextBox: true, margin: 0, objectName: `fl-${nameKey}-l${i}` });
    slide.addText(r[1], { x: x + labelW, y: yy, w: w - labelW, h: rowH, fontSize,
      color: C.accent4, align: "left", isTextBox: true, margin: 0,
      objectName: `fl-${nameKey}-v${i}` });
  });
}

function bullets(slide, { x, y, w, h, items, fontSize = 12.5, nameKey, color = C.accent4 }) {
  slide.addText(items.map((t, i) => ({
    text: t, options: { bullet: { indent: 14 }, breakLine: i !== items.length - 1 },
  })), { x, y, w, h, fontSize, color, align: "left", isTextBox: true, margin: 0,
    paraSpaceAfter: 7, lineSpacingMultiple: 1.08, objectName: `bul-${nameKey}` });
}

/** Takeaway panel, used under or beside figures. */
function takeaway(slide, { x, y, w, h, text, nameKey }) {
  slide.addShape(pres.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.05,
    fill: { color: C.background2 }, line: { color: C.background2, width: 0 },
    objectName: `tk-${nameKey}` });
  slide.addText(text, { x: x + 0.22, y: y + 0.08, w: w - 0.44, h: h - 0.16, fontSize: 12,
    color: C.text2, align: "left", valign: "middle", isTextBox: true, margin: 0,
    lineSpacingMultiple: 1.08, objectName: `tkt-${nameKey}` });
}

/** Figure provenance caption. */
function figNote(slide, text, { x, y, w, nameKey }) {
  slide.addText(text, { x, y, w, h: 0.3, fontSize: 9.5, italic: true, color: C.accent4,
    align: "left", isTextBox: true, margin: 0, objectName: `fignote-${nameKey}` });
}

// ================================================================ SLIDES
pres.addSection({ title: "Opening" });

// -- 1. Title ------------------------------------------------------------
{
  const s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Opening" });
  s.addText("TRAVELERS UNIVERSITY MODELING COMPETITION 2026", { x: M, y: 1.40, w: CW, h: 0.34,
    fontSize: 13, bold: true, charSpacing: 2, color: C.accent1, align: "left", isTextBox: true,
    margin: 0, objectName: "eyebrow" });
  s.addText("Predicting Auto Quote Conversion", { placeholder: "title", x: M, y: 1.82, w: CW,
    h: 0.92, fontSize: 46, bold: true, color: C.background1, align: "left", margin: 0 });
  s.addText([
    { text: "BlueShell Insurance  ·  29,496 labeled quotes  ·  11.17% convert  ·  2015-2018",
      options: { breakLine: true } },
    { text: "Team Uconn_Data_Science  ·  University of Connecticut  ·  13 November 2026",
      options: { fontSize: 13.5, color: C.accent6 } },
  ], { x: M, y: 2.92, w: 10.6, h: 0.9, fontSize: 16, color: C.background1, align: "left",
    isTextBox: true, margin: 0, lineSpacingMultiple: 1.25, objectName: "title-sub" });

  const chips = [["0.7050", "AUC-ROC"], ["29.1%", "Precision, top decile"],
                 ["2.60x", "Top-decile lift"], ["16", "Variables in the model"]];
  chips.forEach(([v, l], i) => {
    const x = M + i * 3.07;
    s.addShape(pres.ShapeType.roundRect, { x, y: 4.60, w: 2.78, h: 1.24, rectRadius: 0.06,
      fill: { color: "2B3566" }, line: { color: "2B3566", width: 0 }, objectName: `chip${i}` });
    s.addText(v, { x: x + 0.22, y: 4.74, w: 2.36, h: 0.56, fontSize: 25, bold: true,
      color: C.accent1, align: "left", isTextBox: true, margin: 0, objectName: `chipv${i}` });
    s.addText(l, { x: x + 0.22, y: 5.30, w: 2.36, h: 0.42, fontSize: 10.5, color: C.accent6,
      align: "left", isTextBox: true, margin: 0, objectName: `chipl${i}` });
  });
  s.addText("All figures are out-of-fold, from 5-fold x 3-repeat cross-validation on the pooled training and validation data.",
    { x: M, y: 6.08, w: CW, h: 0.3, fontSize: 10.5, color: C.accent6, align: "left",
      isTextBox: true, margin: 0, objectName: "title-foot" });
  s.addNotes("Hello. We are Team Uconn_Data_Science. We built a model that ranks incoming auto quotes by how likely they are to bind. Everything you will see is measured out of fold, never on data the model trained on. The headline: AUC 0.705, and 29.1% of the quotes we rank in the top decile actually bind, against an 11.2% base rate.");
}

// -- 2. Executive summary ------------------------------------------------
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Opening" });
  head(s, "What we built, and what the data told us",
    "Four numbers for the model, three findings for the business.");

  const cards = [
    { value: "0.7050", label: "Cross-validated AUC-ROC", sub: "SD 0.0110 across 15 folds\nStandard error 0.0028", key: "auc" },
    { value: "29.1%", label: "Precision in the top decile", sub: "2.60x the 11.17% base rate\nSD 0.0124 across 15 folds", key: "p10" },
    { value: "42%", label: "of buyers in the top 20%", sub: "1,394 of 3,296 converters\nin 5,899 of 29,496 quotes", key: "cap" },
    { value: "16", label: "variables in the final model", sub: "From 43 tested in 31 groups\nEqual accuracy, fewer parts", key: "vars" },
  ];
  cards.forEach((c, i) => statCard(s, { x: M + i * 3.07, y: 1.60, w: 2.78, h: 1.96,
    value: c.value, label: c.label, sub: c.sub, nameKey: c.key }));

  subhead(s, "Three findings", { x: M, y: 3.80, w: CW, size: 16, nameKey: "find" });
  const f = [
    { n: 1, claim: "The market changed on 1 January 2017.",
      evidence: "Before: permuting price costs 0.0250 AUC, education 0.0011. After: price costs 0.0016, education 0.0603. Quote volume fell 57% in the same month." },
    { n: 2, claim: "Channel and shopping behaviour predict nothing here.",
      evidence: "Channel: chi-square(3) = 4.0, p = 0.266, Cramer's V = 0.012. Multi-quote and follow-up speed score at or below zero in permutation importance." },
    { n: 3, claim: "The call notes are a leakage trap, not a feature.",
      evidence: "Notes exist in exactly the 15,184 training rows with CREDIT_SCORE >= 600, and in no validation or holdout row. Encoding them changed AUC by -0.0005 (SD 0.0035)." },
  ];
  f.forEach((r, i) => findingRow(s, { x: M, y: 4.22 + i * 0.84, w: CW, n: r.n,
    claim: r.claim, evidence: r.evidence, nameKey: `f${r.n}` }));
  s.addNotes("Four numbers on the model, three findings on the business. The findings matter more than the AUC, because AUC moves with the fold split and these three do not. I will spend most of the time on finding one.");
}

pres.addSection({ title: "The data" });

// -- 3. The data ---------------------------------------------------------
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "The data" });
  head(s, "The data we modeled",
    "Three tables per split, joined one-to-many on POLICY_ID. One row is scored per quote.");

  factList(s, { x: M, y: 1.62, w: 6.3, labelW: 2.62, nameKey: "shape", rows: [
    ["policies_train", "22,122 quotes  x  26 columns  (labeled)"],
    ["policies_validate", "7,374 quotes  x  24 columns  (labels supplied separately)"],
    ["policies_holdout", "7,375 quotes  x  24 columns  (labels withheld)"],
    ["drivers", "79,615 rows  -  2.16 drivers per quote  (range 1-6)"],
    ["vehicles", "126,922 rows  -  3.44 vehicles per quote  (range 1-8)"],
    ["Modeling set", "29,496 quotes  -  train and validation pooled"],
    ["Target", "3,296 converters  =  11.17%  -  one buyer per 8.9 quotes"],
    ["Quote dates", "2 January 2015 to 31 December 2018"],
    ["Premium", "median $3,760,  IQR $2,249-$6,537,  max $108,608"],
  ]});

  subhead(s, "What we had to fix before modeling", { x: M, y: 4.58, w: 6.3, nameKey: "fix" });
  bullets(s, { x: M, y: 4.94, w: 6.3, h: 1.92, fontSize: 11.5, nameKey: "fix", items: [
    "Six columns are exact arithmetic copies of another column: MONTHLY_PREMIUM = QUOTED_AMT / 12, CREDIT_SCORE_SCALED = CREDIT_SCORE / 100, SAFETY_SCORE_ADJ = 1.25 x SAFETY_RATING, plus two age-in-months pairs. Twins split a variable's importance, so we kept one of each.",
    "TOTAL_NUM_VEH disagrees with the vehicles actually listed on the quote in 79.6% of quotes. The listed count carries signal; the policy field does not.",
    "Missing: CALL_NOTE 48.5%, PRIOR_CARRIER_GRP 10.1%, COV_PKG_TYPE 1.6%, ZIP_CD 0.95%, CREDIT_SCORE 0.63%, QUOTED_AMT 0.22%. CatBoost treats a missing category as its own level, so we did not impute.",
  ]});

  const im = figure(s, "fig03b_quote_volume", { y: 1.62, maxH: 2.6, maxW: 5.7, x: 7.25 });
  takeaway(s, { x: 7.25, y: im.y + im.h + 0.26, w: 5.46, h: 1.3, nameKey: "vol",
    text: "Quote volume fell from 811 in December 2016 to 347 in January 2017, a 57% drop, and recovered to 571 a month by 2018. Whatever happened on that date is the single most important thing in this dataset." });
  figNote(s, "Figure: eda/figures/fig03b_quote_volume.png  ·  monthly quote counts, pooled labeled data",
    { x: 7.25, y: 6.24, w: 5.46, nameKey: "vol" });
  s.addNotes("Three tables, joined on policy id. We score one row per quote, so the driver and vehicle tables get aggregated up. Two data problems mattered. Six columns are exact copies of other columns, which splits a variable's importance across twins. And the policy-level vehicle count disagrees with the vehicles actually listed four times out of five - the listed rows are the ones that carry signal. On the right: quote volume halves in January 2017. Hold that date.");
}

pres.addSection({ title: "Pipeline" });

// -- 4. Pipeline ---------------------------------------------------------
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Pipeline" });
  head(s, "How we got from 43 candidates to one model",
    "Every step followed a rule written before we ran it, on one frozen 5-fold x 3-repeat split (seed 2026).");

  const steps = [
    { n: 1, h: "Clean", b: "Dropped 9 raw columns: 1 identifier, 1 constant, 6 exact copies, 1 post-quote field (CALL_NOTE)." },
    { n: 2, h: "Hypothesize", b: "Wrote 43 candidate variables in 31 business groups. Each carries a stated hypothesis and an expected direction." },
    { n: 3, h: "Screen", b: "One variable at a time: AUC and information value, computed separately for 2015-16 and 2017-18." },
    { n: 4, h: "Rank", b: "Grouped permutation importance inside nested cross-validation, 15 fits. Groups move together, so twins cannot hide." },
    { n: 5, h: "Trim", b: "Kept the smallest set within one standard error of the best: 11 groups, 16 variables, AUC 0.7031." },
    { n: 6, h: "Blend", b: "CatBoost, era-split CatBoost, XGBoost and an EBM glassbox, combined as an equal-weight rank average." },
  ];
  steps.forEach((st, i) => stepChip(s, {
    x: M + (i % 3) * 4.05, y: 1.64 + Math.floor(i / 3) * 1.44, w: 3.82,
    n: st.n, headText: st.h, body: st.b, nameKey: `s${st.n}` }));

  takeaway(s, { x: M, y: 4.64, w: CW, h: 0.94, nameKey: "rule",
    text: "The decision rule, fixed in advance: keep a change only when the mean gain across folds exceeds the standard deviation of the per-fold difference. Fold-to-fold SD is 0.0110, so the standard error on any AUC here is 0.0028. We treat anything under 0.003 as noise, including when it favours us." });

  subhead(s, "What this rule rejected", { x: M, y: 5.76, w: CW, size: 14, nameKey: "rej" });
  para(s, "Adding all 27 dropped variables back: -0.0026  ·  POLICY_ID as a feature: -0.0009  ·  per-year models instead of two eras: worse  ·  seed-averaged bagging: no gain  ·  call-note rules as explicit flags: -0.0005 (SD 0.0035, 9 of 15 folds)",
    { x: M, y: 6.10, w: CW, h: 0.6, nameKey: "rej" });
  s.addNotes("Six steps. The thing I want you to take from this slide is step zero, which is the decision rule in the box. We fixed it before running anything: a change has to beat the fold-to-fold noise to be kept. The standard error is 0.0028, so anything under three thousandths of AUC is noise. That rule killed a lot of our own ideas, which are listed at the bottom.");
}

pres.addSection({ title: "Variable selection" });

// -- 5. Parsimony --------------------------------------------------------
{
  const s = pres.addSlide({ masterName: "FIGURE", sectionTitle: "Variable selection" });
  head(s, "Variable selection: 43 variables add nothing over 16",
    "Accuracy flattens at 11 variable groups. We took the smallest set inside the one-standard-error band.");
  figure(s, "fig_v1_parsimony", { y: 1.58, maxH: 4.2, maxW: 7.5, x: M });
  factList(s, { x: 8.42, y: 1.66, w: 4.28, labelW: 2.16, rowH: 0.30, fontSize: 11.5,
    nameKey: "pars", rows: [
      ["3 groups", "0.6256"], ["5 groups", "0.6671"], ["7 groups", "0.6863"],
      ["9 groups", "0.6981"], ["11 groups (chosen)", "0.7031"], ["15 groups", "0.7016"],
      ["20 groups", "0.7008"], ["31 groups (all)", "0.7016"],
    ]});
  takeaway(s, { x: 8.42, y: 4.28, w: 4.3, h: 1.5, nameKey: "pars2",
    text: "Going from 16 variables to all 43 changes AUC by -0.0015, well inside the 0.0028 standard error. We take the smaller model, because a business partner can read 16 variables and cannot read 43." });
  para(s, "Dropping the six regulated variable groups - gender, marital status, education, credit score, ZIP and age - costs 0.0204 AUC. We report that cost rather than hide it; the decision to pay it belongs to the business, not to us.",
    { x: M, y: 5.98, w: CW, h: 0.56, nameKey: "reg" });
  s.addNotes("This is the variable selection answer. We ranked groups by permutation importance inside nested cross-validation, so the ranking never sees the fold it is scored on, then took the smallest set within one standard error of the best. That is eleven groups, sixteen variables. Going to all forty-three moves AUC by minus fifteen ten-thousandths, which is noise. The last line is the uncomfortable one: the six regulated variable groups are worth about two points of AUC.");
}

// -- 6. Drivers ----------------------------------------------------------
{
  const s = pres.addSlide({ masterName: "FIGURE", sectionTitle: "Variable selection" });
  head(s, "What actually drives the prediction",
    "AUC lost when a whole business group of variables is shuffled. Mean over 15 cross-validation fits.");
  figure(s, "fig_v2_group_importance", { y: 1.58, maxH: 4.34, maxW: 6.5, x: M });
  subhead(s, "Three things worth saying out loud", { x: 7.5, y: 1.62, w: 5.2, size: 15,
    nameKey: "drv" });
  bullets(s, { x: 7.5, y: 1.98, w: 5.2, h: 2.0, fontSize: 12, nameKey: "drv", items: [
    "Household age is the strongest group at 0.0331, ahead of price at 0.0160. Who is buying beats what it costs.",
    "Driver education is second at 0.0240, and almost all of that comes from 2017-18. That is the next slide.",
    "Credit score, home bundling, mileage, parking, vehicle safety, claims history and channel all sit at or below 0.0011. In this dataset they carry nothing.",
  ]});
  takeaway(s, { x: 7.5, y: 5.40, w: 5.22, h: 1.14, nameKey: "drv2",
    text: "We permute variables in groups, not one at a time. Permuting a single column of a duplicated pair understates it, because its twin still carries the signal." });
  s.addNotes("Permutation importance by business group. Household age is the strongest group, ahead of price. Education is second, and essentially all of it comes from the later era. Everything below coverage is inside the noise band - including credit score, home bundling and channel, which are three of the four things a sales organisation would normally bet on.");
}

pres.addSection({ title: "Finding 1: the 2017 break" });

// -- 7. Era importance ---------------------------------------------------
{
  const s = pres.addSlide({ masterName: "FIGURE", sectionTitle: "Finding 1: the 2017 break" });
  head(s, "Finding 1: the market changed on 1 January 2017",
    "Same variables, same model, two eras. Price and education trade places.");
  figure(s, "fig_v3_era_regime", { y: 1.58, maxH: 4.26 });
  takeaway(s, { x: M, y: 5.98, w: CW, h: 0.9, nameKey: "era",
    text: "Price loses 94% of its explanatory power after the break (0.0250 to 0.0016). Driver education gains 57-fold (0.0011 to 0.0603). ZIP region gains 7-fold. Modeling the two eras separately, rather than pooling them with a year variable, is the single largest structural gain we found." });
  s.addNotes("Here is the finding. We computed the same grouped permutation importance separately within each era, inside the same fifteen fits. Price goes from a quarter of a point of AUC to effectively zero. Education goes the other way, by a factor of fifty-seven. Same customers, same quoting system, same variables - split only by date.");
}

// -- 8. Raw-data evidence ------------------------------------------------
{
  const s = pres.addSlide({ masterName: "FIGURE", sectionTitle: "Finding 1: the 2017 break" });
  head(s, "The break is in the raw data, before any model",
    "Observed conversion rates, no model involved. Premium quintiles are cut within each era, so the comparison is like for like.");
  figure(s, "fig_e2_regime_evidence", { y: 1.58, maxH: 4.26 });
  takeaway(s, { x: M, y: 5.98, w: CW, h: 0.9, nameKey: "raw",
    text: "In 2015-16, conversion falls from 16.0% to 5.4% across the premium range, a 10.6 point spread. In 2017-18 the same range moves it only from 12.0% to 8.9%, 3.1 points. Education runs the other way: a 1.8-fold spread before the break and 3.8-fold after, peaking at 26.0% conversion." });
  s.addNotes("This is the same finding without a model anywhere near it - just observed conversion rates in bins. We cut the premium quintiles inside each era so we are not comparing different price levels. Price sensitivity goes from ten and a half points of spread to three. Education goes from one-point-eight-fold to three-point-eight-fold. A judge should be able to check this slide with a pivot table.");
}

// -- 9. PDP --------------------------------------------------------------
{
  const s = pres.addSlide({ masterName: "FIGURE", sectionTitle: "Finding 1: the 2017 break" });
  head(s, "The model learned the same break",
    "Partial dependence from the final CatBoost member, computed inside each era so no curve is extrapolated across the break.");
  figure(s, "fig_e3_pdp_era", { y: 1.58, maxH: 4.26 });
  takeaway(s, { x: M, y: 5.98, w: CW, h: 0.9, nameKey: "pdp",
    text: "Premium: the 2015-16 curve falls 7.2 points from $1.5k to $10k; the 2017-18 curve falls 1.7. Education: flat at +1.0 point across the whole range in 2015-16, against a +10.4 point step in 2017-18, almost all of it between a 0.5 and a 0.75 share of educated drivers. Partial dependence and the raw rates agree on shape and on size." });
  s.addNotes("Partial dependence from the final CatBoost member, and it matches the raw data on both shape and magnitude. Note the education curve on the right: it is not a gradient, it is a step, and it sits between a half and three quarters of the household being educated. That is a segment boundary, not a smooth effect, which is why a tree model finds it and a linear model would not.");
}

pres.addSection({ title: "Negative findings" });

// -- 10. What does not predict -------------------------------------------
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Negative findings" });
  head(s, "What does not predict conversion here",
    "The brief points at channel and shopping behaviour. We tested all three signals. None of them carry information in this data.");

  const im = figure(s, "fig02_channel", { y: 1.62, maxH: 3.2, maxW: 6.2, x: M });
  figNote(s, "Figure: eda/figures/fig02_channel.png  ·  bars are 95% Wilson intervals",
    { x: M, y: im.y + im.h + 0.14, w: 6.2, nameKey: "ch" });

  factList(s, { x: 7.3, y: 1.66, w: 5.4, labelW: 2.5, rowH: 0.30, fontSize: 11.5,
    nameKey: "neg", rows: [
      ["Agent", "11.75%   (n = 7,327)"],
      ["Aggregator", "11.27%   (n = 5,916)"],
      ["Call centre", "10.90%   (n = 5,910)"],
      ["Online", "10.87%   (n = 10,343)"],
      ["All quotes", "11.17%   (n = 29,496)"],
    ]});
  para(s, "Chi-square(3) = 4.0,  p = 0.266,  Cramer's V = 0.012. The widest gap between any channel and the overall rate is 0.58 points, and every interval crosses the overall rate.",
    { x: 7.3, y: 3.24, w: 5.4, h: 0.66, nameKey: "ch2" });

  subhead(s, "The other two behavioural signals", { x: 7.3, y: 4.04, w: 5.4, nameKey: "neg2" });
  factList(s, { x: 7.3, y: 4.40, w: 5.4, labelW: 2.5, rowH: 0.30, fontSize: 11.5,
    nameKey: "neg3", rows: [
      ["Multi-quote shopper", "Cramer's V 0.003,  p = 0.625"],
      ["Follow-up speed", "AUC 0.508 / 0.496 by era"],
      ["Permutation", "channel -0.00002,  shopping -0.00009,"],
      ["importance", "follow-up -0.00005   (all at or below 0)"],
    ]});
  takeaway(s, { x: 7.3, y: 5.66, w: 5.42, h: 0.92, nameKey: "neg4",
    text: "This is worth money. It says BlueShell should not build channel-based or speed-based follow-up rules on this data, and should first check whether these fields are being captured at all." });
  s.addNotes("A negative finding, and we think it is one of the more valuable slides. The brief points at channel, comparison shopping and follow-up speed. All three are flat. Channel's chi-square p-value is 0.27 and Cramer's V is 0.012. Permutation importance for all three is at or below zero. Our read is not that channel does not matter in the real world - it is that these three fields, as captured here, are not informative, and that is worth knowing before anyone builds routing rules on them.");
}

// -- 11. CALL_NOTE leakage ------------------------------------------------
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Negative findings" });
  head(s, "The call notes look like gold and are a trap",
    "CALL_NOTE is free text explaining why a quote was not bound. We audited it instead of mining it, and then excluded it.");

  const cards = [
    { value: "15,184", label: "training rows with a note", sub: "51.5% of labeled quotes", key: "n1", col: C.accent1 },
    { value: "0", label: "validation or holdout rows with a note", sub: "The column is absent entirely", key: "n2", col: C.accent1 },
    { value: "0", label: "exceptions to CREDIT_SCORE >= 600", sub: "Note presence is that rule, exactly", key: "n3", col: C.accent1 },
    { value: "-0.0005", label: "AUC change from encoding the notes", sub: "SD 0.0035, 9 of 15 folds. Noise.", key: "n4", col: C.accent4 },
  ];
  cards.forEach((c, i) => statCard(s, { x: M + i * 3.07, y: 1.62, w: 2.78, h: 2.04,
    value: c.value, label: c.label, sub: c.sub, valueColor: c.col, nameKey: c.key }));

  subhead(s, "What the audit found", { x: M, y: 3.90, w: 6.2, nameKey: "cn" });
  bullets(s, { x: M, y: 4.26, w: 6.2, h: 2.3, fontSize: 11.5, nameKey: "cn", items: [
    "Notes appear in exactly the training rows with CREDIT_SCORE >= 600, with zero exceptions either way. So the 12.44% against 9.83% conversion gap between quotes with and without a note is only the credit effect.",
    "Price objection notes quote QUOTED_AMT to the dollar in 7,889 of 7,889 cases.",
    "Every objection phrase is a deterministic function of a column we already hold: lienholder means loaned + leased > 0; multi-driver means NUM_DRIVERS >= 3; catastrophe means CAT_ZONE >= 4; package means COV_PKG_TYPE is Low or High. Zero violations.",
  ]});

  subhead(s, "Why this answers your leakage question", { x: 7.1, y: 3.90, w: 5.6,
    nameKey: "cn2" });
  bullets(s, { x: 7.1, y: 4.26, w: 5.6, h: 2.3, fontSize: 11.5, nameKey: "cn2", items: [
    "The notes are written after the outcome is known, and the field is absent at scoring time. A model trained on them cannot be deployed.",
    "We tested the five generator thresholds as explicit flags anyway, on the frozen 15 folds: mean change -0.00045. TF-IDF or a language model on this text would be provably circular, not merely weak.",
    "Business value we did keep: the objection counts. Lienholder 3,618, bundle 3,499, package 1,635, multi-driver 915, catastrophe 770.",
  ]});
  s.addNotes("You will ask about leakage, so here it is up front. The call notes are the obvious thing to mine, and they are synthetic in a way we could prove. Note presence is exactly credit score at or above six hundred, with zero exceptions. The price notes quote the premium to the dollar. Every objection phrase is a deterministic function of a column we already model. So text mining here recovers columns we already have. We excluded the field - it is written after the outcome and absent at scoring time - and kept only the objection counts, which are genuinely useful to the sales organisation.");
}

pres.addSection({ title: "The model" });

// -- 12. Methods ---------------------------------------------------------
{
  const s = pres.addSlide({ masterName: "FIGURE", sectionTitle: "The model" });
  head(s, "Methods considered, and the model we chose",
    "Compare within a panel only: the two stages use different folds and different variable sets.");
  figure(s, "fig_m1_method_ladder", { y: 1.58, maxH: 3.44 });
  subhead(s, "Also tried and rejected", { x: M, y: 5.14, w: 6.0, size: 14, nameKey: "rej" });
  bullets(s, { x: M, y: 5.46, w: 6.0, h: 1.4, fontSize: 11.5, nameKey: "rej", items: [
    "Neural network (RealMLP), random forest, monotonic-constraint GBM, logistic GLM with splines, two-level stacking, ranking objective",
    "A stacked logistic combiner beat the rank average by 0.0012 in one test and lost in another, so we kept the simpler rule",
  ]});
  subhead(s, "Why this blend", { x: 7.1, y: 5.14, w: 5.6, size: 14, nameKey: "why" });
  bullets(s, { x: 7.1, y: 5.46, w: 5.6, h: 1.4, fontSize: 11.5, nameKey: "why", items: [
    "Four families, Spearman correlation between members 0.880 to 0.959 - correlated enough to be right, different enough to help",
    "Equal weights, no weight fitting, so there is nothing extra to overfit. The blend wins 14 of 15 folds (+0.0029)",
  ]});
  s.addNotes("Methods. Stage one was a screening pass on raw columns - logistic regression, LightGBM, XGBoost - which told us gradient boosting was the right family, and that is all we asked of it. Stage two is the real comparison on the final variable set. The glassbox EBM is the weakest single model at 0.695, but we keep it in the blend because it is the one we can show you a shape function for. Equal weights, no weight fitting, and the blend beats the best single model in fourteen of fifteen folds.");
}

// -- 13. Interpretability -------------------------------------------------
{
  const s = pres.addSlide({ masterName: "FIGURE", sectionTitle: "The model" });
  head(s, "How we interpreted the model",
    "SHAP on the CatBoost member and term importance from the EBM glassbox, computed on all 29,496 labeled quotes.");
  figure(s, "fig_e1_importance", { y: 1.58, maxH: 4.30 });
  takeaway(s, { x: M, y: 6.02, w: CW, h: 0.86, nameKey: "shap",
    text: "Two model families, fitted independently, rank the same variables on top and split price and education by era the same way. We read SHAP for the ranking, the EBM shape functions for the direction, and era-split partial dependence for the magnitude. Where all three agreed we report it; where they did not, it is not on a slide." });
  s.addNotes("How we interpreted it. SHAP on CatBoost, term importance on the EBM, and era-split partial dependence. The point of this slide is agreement: two independently fitted model families put the same variables on top, and both split price and education by era in the same direction. We used SHAP for ranking, the EBM shape functions for direction, and partial dependence for magnitude - and we only claimed things all three agreed on.");
}

pres.addSection({ title: "Evaluation" });

// -- 14. Decile lift ------------------------------------------------------
{
  const s = pres.addSlide({ masterName: "FIGURE", sectionTitle: "Evaluation" });
  head(s, "Evaluation: AUC 0.7050, top-decile precision 29.1%",
    "AUC 0.7050 (SD 0.0110, standard error 0.0028). Top-decile precision 0.2905 (SD 0.0124), a lift of 2.60x on an 11.17% base rate.");
  figure(s, "fig_m2_decile_lift", { y: 1.58, maxH: 4.26 });
  takeaway(s, { x: M, y: 5.98, w: CW, h: 0.9, nameKey: "lift",
    text: "Deciles fall monotonically from 2.60x to 0.24x with no inversions, which is what makes the score usable as a work queue. The top decile holds 857 of 3,296 buyers. The top two hold 1,394 of them - 42% of every buyer in the book, inside 20% of the quotes, at a 23.6% hit rate." });
  s.addNotes("The two metrics the competition asks for. AUC 0.7050, standard deviation 0.0110 across fifteen folds. Top-decile precision 29.05%, a lift of 2.6 on an 11.2% base rate. The left panel is monotone with no inversions - operationally that matters more than the AUC, because it means you can hand a sales team a decile and it behaves. The right panel is the one a business leader should look at: forty-two percent of all buyers sit in the top twenty percent of scores.");
}

// -- 15. Calibration ------------------------------------------------------
{
  const s = pres.addSlide({ masterName: "FIGURE", sectionTitle: "Evaluation" });
  head(s, "The scores are probabilities, not only a ranking",
    "Ten equal-count bins of predicted probability against observed conversion, with 95% Wilson intervals.");
  figure(s, "fig_m3_calibration_roc", { y: 1.58, maxH: 4.26 });
  takeaway(s, { x: M, y: 5.98, w: CW, h: 0.9, nameKey: "cal",
    text: "Brier score 0.0930. Nine of the ten bins sit on the diagonal inside their interval; the top bin predicts 27.2% where 28.9% converted, so the model is 1.7 points conservative exactly where it matters least. A calibrated score supports expected-value decisions - which quote to discount, and by how much - not just sorting a list." });
  s.addNotes("Calibration, because a ranking alone cannot support a pricing decision. Nine of ten bins land on the diagonal inside their confidence interval. The top bin is one point seven conservative - it predicts twenty-seven percent where twenty-nine converted - which errs in the safe direction. Brier score 0.093. This is what lets BlueShell multiply the score by a margin and get an expected value, instead of only sorting a call list.");
}

// -- 16. Overfitting ------------------------------------------------------
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Evaluation" });
  head(s, "How we guarded against overfitting",
    "The holdout labels are withheld, so every number in this deck is out-of-fold on the 29,496 labeled quotes.");

  const left = [
    ["Resampling", "5-fold x 3-repeat stratified cross-validation, 15 fits. One frozen split, seed 2026, reused for every comparison in the project, so all results are paired."],
    ["Nested CV", "Variable ranking happens inside each outer fold. The ranking never sees the fold it is scored on, so the selection itself is validated."],
    ["Decision rule", "Mean gain must exceed the SD of the per-fold difference. Fixed before the experiments were run."],
    ["Regularization", "CatBoost held at 700 iterations, depth 4, L2 = 10. Shallow trees, strong penalty, and no early stopping on a fold we also score."],
  ];
  const right = [
    ["No fitted weights", "Equal-weight rank average. A stacked combiner was tested and dropped, so nothing in the blend is fitted to the validation folds."],
    ["Noise floor", "SD 0.0110 across folds gives a 0.0028 standard error. Any difference under 0.003 is reported as noise, in both directions."],
    ["Drift check", "Adversarial validation of training against holdout, and the holdout covers the same 2015-2018 window, so the era split is not a train-only artefact."],
    ["Leakage control", "CALL_NOTE, POLICY_ID, SPLIT_FLAG and the six duplicate columns excluded. POLICY_ID as a feature was tested: -0.0009."],
  ];
  [left, right].forEach((col, ci) => col.forEach((r, i) => {
    const x = M + ci * 6.2, y = 1.62 + i * 1.22;
    s.addText(r[0], { x, y, w: 5.75, h: 0.3, fontSize: 14, bold: true, color: C.text2,
      align: "left", isTextBox: true, margin: 0, objectName: `ofh-${ci}-${i}` });
    s.addText(r[1], { x, y: y + 0.30, w: 5.75, h: 0.86, fontSize: 11.5, color: C.accent4,
      align: "left", isTextBox: true, margin: 0, lineSpacingMultiple: 1.06,
      objectName: `ofb-${ci}-${i}` });
  }));
  takeaway(s, { x: M, y: 6.40, w: CW, h: 0.50, nameKey: "of",
    text: "The honest caveat: we ran many experiments against the same frozen folds. That is selection pressure on the folds themselves, so the true out-of-sample AUC is likely a little below 0.7050." });
  s.addNotes("Overfitting controls. The two that matter most: the variable ranking happens inside each outer fold, so the selection is itself cross-validated; and nothing in the blend has fitted weights. The last line is the honest caveat - we ran a lot of experiments against one frozen split, which is selection pressure on those folds, so the true out-of-sample number is probably a shade under 0.705. We would rather say that than have you ask it.");
}

pres.addSection({ title: "Using it" });

// -- 17. Recommendation ---------------------------------------------------
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Using it" });
  head(s, "What BlueShell should do with this",
    "Four recommendations, each tied to a number on an earlier slide.");

  const recs = [
    { n: 1, claim: "Work the quote book in score order, not arrival order.",
      evidence: "The top two deciles are 20% of quotes and 42% of buyers, at a 23.6% hit rate against an 11.17% baseline. The bottom three deciles convert at 0.24x to 0.49x and should get an automated touch, not a call." },
    { n: 2, claim: "Stop treating price as the universal lever after 2017.",
      evidence: "Across the entire premium range, 2017-18 conversion moves 3.1 points, against 10.6 points in 2015-16. Discounting buys far less than it used to. Find out what changed before spending more margin on it." },
    { n: 3, claim: "Target the educated-household segment, and find out why it appeared.",
      evidence: "Households where more than half the drivers hold higher education convert at 26.0% in 2017-18, which is 3.8x the lowest band. The effect is a step at the 0.5 to 0.75 boundary, not a gradient. It is the highest-value segment in the data, and the one carrying the largest fairness question." },
    { n: 4, claim: "Do not build channel or follow-up-speed rules on this data.",
      evidence: "No channel differs from the 11.17% overall rate by more than 0.58 points (p = 0.266), and follow-up speed scores AUC 0.508. Either these fields are not captured properly, or the effect is genuinely absent. Check the capture first." },
  ];
  recs.forEach((r, i) => findingRow(s, { x: M, y: 1.60 + i * 1.26, w: CW, n: r.n,
    claim: r.claim, evidence: r.evidence, evH: 0.62, nameKey: `r${r.n}` }));
  takeaway(s, { x: M, y: 6.54, w: CW, h: 0.46, nameKey: "dep",
    text: "Deployment shape: score nightly, publish the decile and the calibrated probability, and refit when the decile lift chart stops being monotone." });
  s.addNotes("Four recommendations, each tied back to a number. Number one is operational and available immediately: work the book in score order. Numbers two and three come out of the 2017 break - price buys less than it used to, and the educated-household segment is where the conversion is. Number four saves money by not being spent. And the deployment line at the bottom: the monotonicity of the decile chart is the monitoring metric, not the AUC.");
}

// -- 18. Concerns and questions -------------------------------------------
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Using it" });
  head(s, "Concerns, and what we would ask for",
    "Where we think this model is weak, and the data that would fix it.");

  subhead(s, "Concerns about the model", { x: M, y: 1.60, w: 5.9, size: 15,
    color: C.accent1, nameKey: "con" });
  bullets(s, { x: M, y: 1.96, w: 5.9, h: 2.9, fontSize: 11.5, nameKey: "con", items: [
    "Fairness. The model keeps six regulated variable groups, and driver education - restricted in several states, and a strong income and race proxy - is the largest single driver after 2017. Removing all six costs 0.0204 AUC. That trade is a legal and business decision; we have priced it rather than made it.",
    "Generalization. The era split is fitted to two regimes found in four years of data. If a third regime begins, the model will not notice it; the decile lift chart will.",
    "Face validity. The post-2017 price effect is weaker than any insurance pricing intuition would predict. We report it because it is in the raw data too, but we would not ship it into live pricing without understanding the cause.",
    "Provenance. This is a synthetic dataset. The call-note audit exposes deterministic generator rules, so effect sizes here should not be read as market estimates.",
  ]});

  subhead(s, "Questions we have about the data", { x: 7.1, y: 1.60, w: 5.6, size: 15,
    color: C.accent1, nameKey: "q" });
  bullets(s, { x: 7.1, y: 1.96, w: 5.6, h: 1.8, fontSize: 11.5, nameKey: "q", items: [
    "What happened on 1 January 2017 - a rate filing, a change in channel mix, or a change in what is recorded as a quote?",
    "Quote volume halved that month and stayed halved for a year. Business decision, or data-capture change?",
    "Is QUOTED_AMT our premium only, or the premium the customer saw next to competitors?",
  ]});
  subhead(s, "Variables not in the data that would help", { x: 7.1, y: 3.86, w: 5.6, size: 15,
    color: C.accent1, nameKey: "v" });
  bullets(s, { x: 7.1, y: 4.22, w: 5.6, h: 2.5, fontSize: 11.5, nameKey: "v", items: [
    "Competitor premium at quote time, and the customer's current premium. Price only predicts conversion relative to the alternative, and we never see the alternative.",
    "Number of carriers quoted, and where BlueShell ranked on price within that set.",
    "Session behaviour: time on page, coverage edits, quote revisions, abandonment point.",
    "Current policy expiry date, since conversion should spike inside the renewal window.",
    "Whether a discount was requested or merely offered, and the agent or agency identity.",
  ]});
  s.addNotes("Concerns first, because you will ask. The big one is fairness: education is our largest post-2017 driver, it is restricted in several states, and it proxies income and race. We have priced the removal of all six regulated groups at about two points of AUC rather than quietly making that call ourselves. On the right, the questions. The first is the one we would most like answered - what happened on the first of January 2017 - because the whole model is shaped around a break we can measure and cannot explain. And the single most valuable missing variable is the competitor's price, because price only predicts conversion relative to an alternative we never observe.");
}

// -- 19. Close -------------------------------------------------------------
{
  const s = pres.addSlide({ masterName: "CLOSE_DARK", sectionTitle: "Using it" });
  s.addText("Where we landed", { placeholder: "title", x: M, y: 0.48, w: CW, h: 0.70,
    fontSize: 30, bold: true, color: C.background1, align: "left", margin: 0 });

  const cards = [
    { v: "0.7050", l: "AUC-ROC", d: "SD 0.0110 over 15 folds" },
    { v: "29.1%", l: "Top-decile precision", d: "2.60x the base rate" },
    { v: "42%", l: "of buyers in 20% of quotes", d: "23.6% hit rate" },
    { v: "16", l: "variables, each with a hypothesis", d: "Down from 43 tested" },
  ];
  cards.forEach((c, i) => {
    const x = M + i * 3.07;
    s.addShape(pres.ShapeType.roundRect, { x, y: 1.52, w: 2.78, h: 1.78, rectRadius: 0.06,
      fill: { color: "2B3566" }, line: { color: "2B3566", width: 0 }, objectName: `cc${i}` });
    s.addText(c.v, { x: x + 0.22, y: 1.64, w: 2.36, h: 0.58, fontSize: 29, bold: true,
      color: C.accent1, align: "left", isTextBox: true, margin: 0, objectName: `ccv${i}` });
    s.addText(c.l, { x: x + 0.22, y: 2.24, w: 2.36, h: 0.58, fontSize: 11.5, bold: true,
      color: C.background1, align: "left", isTextBox: true, margin: 0, objectName: `ccl${i}` });
    s.addText(c.d, { x: x + 0.22, y: 2.86, w: 2.36, h: 0.36, fontSize: 10, color: C.accent6,
      align: "left", isTextBox: true, margin: 0, objectName: `ccd${i}` });
  });

  s.addText("The three things we would want remembered", { x: M, y: 3.60, w: CW, h: 0.34,
    fontSize: 16, bold: true, color: C.background1, align: "left", isTextBox: true, margin: 0,
    objectName: "close-sub" });
  const items = [
    ["The 2017 break is the finding.", "Price drove conversion before it and barely moves it after; driver education replaced it. Modeling the eras separately was our largest structural gain."],
    ["The negative results are findings too.", "Channel, comparison shopping and follow-up speed carry no signal, and the call notes are a provable leakage trap. Knowing that stops BlueShell building on sand."],
    ["We chose 16 variables over 43 on purpose.", "The accuracy is the same inside the standard error, and the smaller model is one a business partner can actually read and challenge."],
  ];
  items.forEach((it, i) => {
    const y = 4.02 + i * 0.84;
    s.addText(String(i + 1), { x: M, y: y - 0.02, w: 0.4, h: 0.4, fontSize: 22, bold: true,
      color: C.accent1, align: "left", isTextBox: true, margin: 0, objectName: `cn${i}` });
    s.addText(it[0], { x: M + 0.44, y, w: CW - 0.44, h: 0.3, fontSize: 14, bold: true,
      color: C.background1, align: "left", isTextBox: true, margin: 0, objectName: `ct${i}` });
    s.addText(it[1], { x: M + 0.44, y: y + 0.29, w: CW - 0.44, h: 0.5, fontSize: 11.5,
      color: C.accent6, align: "left", isTextBox: true, margin: 0, lineSpacingMultiple: 1.06,
      objectName: `cb${i}` });
  });
  s.addText("Thank you. Questions welcome.", { x: M, y: 6.58, w: CW, h: 0.36, fontSize: 15,
    bold: true, color: C.accent1, align: "left", isTextBox: true, margin: 0,
    objectName: "close-thanks" });
  s.addNotes("To close. Four numbers and three things we would want remembered. If you take one thing: the 2017 break is the finding, not the AUC - the AUC will move with whatever split you score us on, and the break is in the raw data where anyone can check it. Thank you, and we are happy to take questions.");
}

// ---------------------------------------------------------------- write
(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
