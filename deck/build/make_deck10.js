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
  fig_e3_pdp_era: 2691 / 1158, fig02_channel: 1784 / 965, fig_x1_error: 3162 / 1067, fig_a1_ablation: 3544 / 1071,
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


// Ablation numbers, from deck/tables/ablation_summary.csv
const FE = { a0: "0.6403", a4: "0.7021", gain: "+0.0619", era: "+0.0011", blend: "0.7050" };

// ================================================================ SLIDES
pres.addSection({ title: "The problem" });

// -- 1. What we were asked, and what we built ----------------------------
{
  const s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "The problem" });
  s.addText("TRAVELERS UNIVERSITY MODELING COMPETITION 2026  ·  BLUESHELL AUTO QUOTE CONVERSION",
    { x: M, y: 1.26, w: CW, h: 0.34, fontSize: 12, bold: true, charSpacing: 1.6,
      color: C.accent1, align: "left", isTextBox: true, margin: 0, objectName: "eyebrow" });
  s.addText("Which quotes turn into policies", { placeholder: "title", x: M, y: 1.68, w: CW,
    h: 0.92, fontSize: 44, bold: true, color: C.background1, align: "left", margin: 0 });
  s.addText([
    { text: "BlueShell quotes a price to a customer. Sometimes the customer buys. We predict which quotes get bought, so the sales team can work the best ones first.",
      options: { breakLine: true } },
    { text: "The data: 29,496 quotes from 2015 to 2018 with the answer recorded, in three tables - policy, driver and vehicle. 11.17% of them converted.",
      options: { breakLine: true, color: C.accent6 } },
    { text: "What we built: 16 features and four models, averaged. This talk is in that order - what the data hides, which features we kept and why, which models we tried, how we tested them, and where the model is wrong.",
      options: { color: C.accent6 } },
  ], { x: M, y: 2.72, w: 11.6, h: 1.30, fontSize: 14.5, color: C.background1, align: "left",
    isTextBox: true, margin: 0, lineSpacingMultiple: 1.2, objectName: "framing" });

  const chips = [["0.7050", "AUC, out of fold", "SD 0.0110 over 15 folds"],
                 ["29.1%", "buy rate in the top decile", "2.60x the 11.17% average"],
                 ["3.4", "quotes worked per sale", "8.9 if worked in arrival order"],
                 [FE.gain, "AUC from the features", "same model, same folds"]];
  chips.forEach(([v, l, d], i) => {
    const x = M + i * 3.07;
    s.addShape(pres.ShapeType.roundRect, { x, y: 4.30, w: 2.78, h: 1.60, rectRadius: 0.06,
      fill: { color: "2B3566" }, line: { color: "2B3566", width: 0 }, objectName: "chip" + i });
    s.addText(v, { x: x + 0.22, y: 4.44, w: 2.36, h: 0.56, fontSize: 25, bold: true,
      color: C.accent1, align: "left", isTextBox: true, margin: 0, objectName: "chipv" + i });
    s.addText(l, { x: x + 0.22, y: 5.02, w: 2.36, h: 0.38, fontSize: 11.5, bold: true,
      color: C.background1, align: "left", isTextBox: true, margin: 0, objectName: "chipl" + i });
    s.addText(d, { x: x + 0.22, y: 5.40, w: 2.36, h: 0.40, fontSize: 9.5, color: C.accent6,
      align: "left", isTextBox: true, margin: 0, objectName: "chipd" + i });
  });
  s.addText("Team Uconn_Data_Science  ·  University of Connecticut  ·  every number in this deck is out of fold on the 29,496 labeled quotes",
    { x: M, y: 6.18, w: CW, h: 0.32, fontSize: 11, color: C.accent6, align: "left",
      isTextBox: true, margin: 0, objectName: "title-foot" });
  s.addNotes("We are Team Uconn_Data_Science. The job is simple to state. BlueShell quotes a price, and we predict whether the customer buys, so sales can work the best quotes first. We have 29,496 quotes with the answer, spread over three tables, and about one in nine converted. The four numbers at the bottom are the ones we will defend. The last one matters most to us: almost all of our accuracy came from the features we built, not from the model we chose.");
}

pres.addSection({ title: "What the data hides" });

// -- 2. Problems in the data ---------------------------------------------
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "What the data hides" });
  head(s, "Four problems in the data, and what we did",
    "We found these by reading the three tables. A summary table shows none of them. Each one changed a decision.");

  const rows = [
    { n: 1, claim: "The call notes cannot be used, so we dropped them.",
      evidence: "Notes appear in exactly the 15,184 training rows with a credit score of 600 or more, with zero exceptions either way, and in no validation or holdout row at all. They also quote the premium to the dollar in 7,889 of 7,889 cases. As explicit flags they are worth -0.0005 AUC." },
    { n: 2, claim: "Six columns are copies of six other columns.",
      evidence: "MONTHLY_PREMIUM is QUOTED_AMT divided by 12. CREDIT_SCORE_SCALED is CREDIT_SCORE divided by 100. SAFETY_SCORE_ADJ is 1.25 times SAFETY_RATING. Two more pairs hold age in months. A copy splits a variable's importance in two, so we kept one of each pair and measured importance in groups." },
    { n: 3, claim: "The vehicle count on the policy is wrong in 79.6% of quotes.",
      evidence: "TOTAL_NUM_VEH disagrees with the number of rows in the vehicle table. We counted the vehicles actually listed instead. The policy field ranks as noise, so it is not in the model." },
    { n: 4, claim: "Train and holdout look the same, so a random split is fair.",
      evidence: "The population stability index is at most 0.021 on 43 of 43 features, and both cover the same 2015 to 2018 window. So random folds mirror how we are scored. The customers do not change over time. What makes them buy does." },
  ];
  rows.forEach((r, i) => findingRow(s, { x: M, y: 1.60 + i * 1.30, w: 7.3, n: r.n,
    claim: r.claim, evidence: r.evidence, evH: 0.92, nameKey: "q" + r.n }));

  const im = figure(s, "fig03b_quote_volume", { y: 1.62, maxH: 2.4, maxW: 4.9, x: 8.14 });
  figNote(s, "Quotes per month, pooled labeled data", { x: 8.14, y: im.y + im.h + 0.10,
    w: 4.6, nameKey: "vol" });
  takeaway(s, { x: 8.14, y: 4.52, w: 4.58, h: 2.12, nameKey: "vol",
    text: "Quotes per month fall from 811 in December 2016 to 347 in January 2017, a 57% drop, then hold near 571 through 2018. No feature drifts. The state and channel mix keep their shares. So the customers did not change. The business did. The next slide shows what that did to conversion." });
  s.addNotes("We are skipping the data dictionary. These are the four things we found by reading the files. One: the call notes cannot be used. They exist for exactly the training rows with credit score six hundred or more, zero exceptions, and they do not exist in validation or holdout at all. Two: six columns are copies of six others, which quietly halves their measured importance. Three: the vehicle count on the policy is wrong four times in five. Four, and this is the one that shaped everything after it: the features do not drift between train and holdout, so random cross-validation is valid. What changes over time is not the customers. It is what makes them buy. The chart on the right is where we noticed it.");
}

// -- 3. The main finding -------------------------------------------------
{
  const s = pres.addSlide({ masterName: "FIGURE", sectionTitle: "What the data hides" });
  head(s, "Price mattered before 2017. Education matters after.",
    "Observed conversion rates. No model involved. Premium quintiles are cut inside each period, so we compare like with like.");
  figure(s, "fig_e2_regime_evidence", { y: 1.62, maxH: 3.44, maxW: 7.86, x: M });
  figNote(s, "Labeled quotes: 18,471 before 1 January 2017 and 11,025 after",
    { x: M, y: 5.18, w: 7.86, nameKey: "era" });

  subhead(s, "Check it without our code", { x: M, y: 5.58, w: 7.86, size: 14, nameKey: "chk" });
  para(s, "Group the labeled quotes by whether QUOTE_DT falls in 2017 or later. Cut QUOTED_AMT into quintiles inside each group. Average CONVERT_IND. The left panel comes back. We lead with this chart rather than a model output because it does not depend on trusting our code, our folds or our settings.",
    { x: M, y: 5.92, w: 7.86, h: 0.96, nameKey: "chk" });

  subhead(s, "The model says the same thing", { x: 8.66, y: 1.66, w: 4.1, size: 14.5,
    nameKey: "era" });
  para(s, "AUC lost when a whole group of variables is shuffled, measured inside each period over the same 15 fits.",
    { x: 8.66, y: 2.02, w: 4.06, h: 0.6, size: 11, nameKey: "era" });
  factList(s, { x: 8.66, y: 2.70, w: 4.06, labelW: 2.06, rowH: 0.30, fontSize: 11.5,
    nameKey: "era", rows: [
      ["Group", "2015-16  ->  2017-18"],
      ["Price", "0.0250  ->  0.0016"],
      ["Driver education", "0.0011  ->  0.0603"],
      ["ZIP region", "0.0021  ->  0.0149"],
      ["Household age", "0.0309  ->  0.0344"],
    ]});
  takeaway(s, { x: 8.66, y: 4.36, w: 4.06, h: 2.26, nameKey: "era2",
    text: "Price loses 94% of its power across the break. Driver education gains 57 times. Household age is the one group that holds steady, which is why it is the strongest variable overall.\n\nSame customers, same quoting system, same variables. The only thing we split on is the date." });
  s.addNotes("This is our main finding. The left panel has no model in it. These are observed conversion rates in bins, and the premium quintiles are cut inside each period, so we are not comparing different price levels. Before 2017, conversion falls ten and a half points across the premium range. After 2017, the same range moves it three points. Education runs the other way: one-point-eight-fold becomes three-point-eight-fold, and it peaks at twenty-six percent. The table on the right is the model-side version of the same statement. A judge can check the left panel with a pivot table, and that is why we lead with it.");
}

pres.addSection({ title: "Testing ourselves" });

// -- 4. Validation and overfitting ---------------------------------------
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Testing ourselves" });
  head(s, "How we tested the model and avoided overfitting",
    "One split, fixed before the first experiment and used for every experiment since. So every number in this deck is a paired comparison on the same folds.");

  const left = [
    ["One split, frozen", "5 folds times 3 repeats, stratified, 15 fits, seed 2026. We never re-split. So we compare fold against matching fold, never one average against another."],
    ["Feature choice inside the folds", "The variable ranking runs in a nested loop inside each outer fold. It never sees the fold it is scored on. So the choice of features is tested too, not just the model."],
    ["Nothing in the final model is fitted to the folds", "Equal weights, no stacking, no bagging, no fitted combiner. There is no second layer that could learn these folds."],
  ];
  const right = [
    ["The noise floor, measured first", "The spread between folds is 0.0110, which puts the standard error on any AUC here at 0.0028. We call anything under 0.003 noise, in both directions."],
    ["The keep rule, written first", "Keep a change only when its mean gain over the 15 folds is larger than the spread of the per-fold difference. We also report how many folds improved, because 8 of 15 is chance."],
    ["What the rule threw out", "All 27 dropped features added back: -0.0026. The 10 weakest: -0.0036. POLICY_ID as a feature: -0.0009. Call notes as flags: -0.0005. A fitted combiner and seed averaging: both dropped."],
  ];
  [left, right].forEach(function (col, ci) {
    col.forEach(function (r, i) {
      const x = M + ci * 6.2, y = 1.62 + i * 1.46;
      s.addText(r[0], { x, y, w: 5.75, h: 0.32, fontSize: 15, bold: true, color: C.text2,
        align: "left", isTextBox: true, margin: 0, objectName: "vh-" + ci + "-" + i });
      s.addText(r[1], { x, y: y + 0.32, w: 5.75, h: 1.08, fontSize: 11.5, color: C.accent4,
        align: "left", isTextBox: true, margin: 0, lineSpacingMultiple: 1.06,
        objectName: "vb-" + ci + "-" + i });
    });
  });

  takeaway(s, { x: M, y: 6.06, w: CW, h: 0.84, nameKey: "val",
    text: "One caveat we raise ourselves. We ran many experiments against one frozen split, which is selection pressure on those folds, so the true out-of-sample AUC is probably a little below 0.7050. We would rather say that than be caught by it. It is also why this deck leads with findings you can see in the raw data. Those do not move when the split moves." });
  s.addNotes("Validation before results, because the results only mean something if this slide holds. Three things matter most. The ranking of variables happens inside each outer fold, so the feature choice is cross-validated as well, not fitted to the whole set. The noise floor is three thousandths of AUC. We measured it from the fold spread first and then held ourselves to it, including when it cost us a result we liked. And nothing in the final model is fitted to the folds, so there is no second layer to overfit. The box at the bottom is the caveat we owe you: many experiments, one split, so expect the true number a little below ours.");
}

pres.addSection({ title: "Features" });

// -- 5. Feature selection ------------------------------------------------
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Features" });
  head(s, "How we chose which features to keep",
    "52 columns in, 16 features out. The rule for each cut was written before we ran it.");

  const steps = [
    { n: 1, headText: "Write the hypothesis first",
      body: "One sentence for every candidate: why it should matter, and in which direction, written before any test. The three tables give 52 raw columns, which become 43 candidates in 31 business groups." },
    { n: 2, headText: "Remove what cannot be used",
      body: "Nine columns go on sight: one identifier, one constant column, the call notes, and six exact copies of other columns. Each one is logged with the reason." },
    { n: 3, headText: "Test each one alone, then inside the model",
      body: "One-variable AUC in each period, then grouped permutation importance inside nested cross-validation. Eleven candidates carry no signal either way and are dropped." },
    { n: 4, headText: "Keep the smallest set that is as good",
      body: "The smallest group set within one standard error of the best. That is 16 features in 11 groups: AUC 0.7031, against 0.7016 for all 43 candidates." },
  ];
  steps.forEach((r, i) => stepChip(s, { x: M, y: 1.60 + i * 1.18, w: 6.5, n: r.n,
    headText: r.headText, body: r.body, nameKey: "sel" + r.n }));

  figure(s, "fig_v1_parsimony", { y: 1.64, maxH: 2.46, maxW: 5.42, x: 7.82 });
  figNote(s, "AUC against the number of variable groups kept", { x: 7.3, y: 4.16, w: 5.4,
    nameKey: "pars" });
  takeaway(s, { x: 7.3, y: 4.48, w: 5.42, h: 1.70, nameKey: "pars",
    text: "We then added the dropped features back, to check the cut was right. All 27 together: -0.0026. The 10 weakest: -0.0036. Six stable extras: +0.0005, and only 10 of 15 folds improved. None earned a place back. Dropping the six regulated groups - gender, marital status, education, credit score, ZIP and age - costs 0.0204 AUC. That trade is the business's call, not ours." });
  para(s, "The 16 we kept: mean, youngest and oldest driver age; educated share; log premium; price per vehicle; vehicles listed; drivers crossed with listed vehicles; quote year; the 2017 era flag; CAT zone; prior carrier; ZIP region; state; discount flag; coverage package.",
    { x: M, y: 6.30, w: CW, h: 0.60, nameKey: "kept" });
  s.addNotes("This is how we chose the features, and the order matters. We wrote a hypothesis for each candidate before testing it, so nothing got in just because the data liked it. We dropped nine columns on sight, for reasons we logged. We tested each candidate alone in each period, then in groups inside nested cross-validation. Then we took the smallest set of groups that was still within one standard error of the best, which is sixteen features in eleven groups. Going to all forty-three moves AUC by fifteen ten-thousandths, which is noise. And we checked the cut by adding the dropped features back, which only made it worse. The line at the bottom is the uncomfortable one: the six regulated groups are worth about two points of AUC, and that trade is not ours to make.");
}

// -- 6. Feature engineering ----------------------------------------------
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Features" });
  head(s, "The features we built, and why each one matters",
    "Four features we wrote by hand, each from a hypothesis about how people buy insurance, not from an automatic generator.");

  const feats = [
    { n: 1, claim: "Buying is a household decision, so we summed the driver table.",
      evidence: "AGE_MEAN, AGE_MIN, AGE_MAX and EDU_SHARE, one row per quote. Household age is the strongest group in permutation importance at 0.0331, ahead of price at 0.0160." },
    { n: 2, claim: "Count the vehicles actually listed, not the ones the policy claims.",
      evidence: "VEH_ROWS, and driver count crossed with listed vehicles. This came from a second pass: the policy field we started with is wrong in 79.6% of quotes and ranks as noise." },
    { n: 3, claim: "A premium means nothing without the cover it buys.",
      evidence: "PRICE_PER_VEHICLE and log premium. A 6,000 dollar quote covering four cars is not the same signal as 6,000 dollars covering one." },
    { n: 4, claim: "Give one model both periods: era-masked columns.",
      evidence: "LOG_PRICE_PRE2017, LOG_PRICE_POST2017, EDU_PRE2017, EDU_POST2017. Each column is empty outside its own period. So one tree can split on price in one market and on education in the other, and the additive EBM gets an interaction it cannot otherwise express at all." },
  ];
  feats.forEach((r, i) => findingRow(s, { x: M, y: 1.66 + i * 1.24, w: 6.5, n: r.n,
    claim: r.claim, evidence: r.evidence, evH: 0.86, nameKey: "fe" + r.n }));

  figure(s, "fig_e3_pdp_era", { y: 1.70, maxH: 2.46, maxW: 5.6, x: 7.3 });
  figNote(s, "Partial dependence from the final CatBoost member, computed inside each period",
    { x: 7.3, y: 4.26, w: 5.4, nameKey: "pdp" });
  takeaway(s, { x: 7.3, y: 4.64, w: 5.42, h: 2.0, nameKey: "pdp",
    text: "This is the era-masked columns working. Premium costs 7.2 points of conversion across the range in 2015-16, and 1.7 points after. Education is flat before the break, then a 10.4 point step after it. It is a step at the 0.5 to 0.75 boundary, not a slope. That is a segment edge, so trees find it and a straight line does not." });
  s.addNotes("Four features we wrote by hand, and the reason for each. The first three are about reading the household rather than the policy record: who is on the quote, how many cars are really listed, and what the premium buys. The fourth is the one to remember. Instead of adding a year variable and hoping the model found the interaction, we gave it a price column that is empty after 2016 and another that is empty before 2017, and the same for education. One model, two markets. And the additive glassbox model gets an interaction it could not otherwise represent. The chart shows it working: a flat education curve before the break and a ten-point step after it.");
}

// -- 7. Ablation ---------------------------------------------------------
{
  const s = pres.addSlide({ masterName: "FIGURE", sectionTitle: "Features" });
  head(s, "How much the feature work was worth",
    "One CatBoost with the same settings on every step except the last, which is the four-model average. The same 15 folds all the way down, so every gain is a paired difference.");
  figure(s, "fig_a1_ablation", { y: 1.62, maxH: 3.86 });
  takeaway(s, { x: M, y: 5.62, w: CW, h: 1.28, nameKey: "abl",
    text: "Reading left. The policy table on its own is worth " + FE.a0 + ". Joining and summing the driver and vehicle tables adds 0.0524 of the 0.0647 total, and wins 15 of 15 folds twice over, so the accuracy came from the tables we joined, not from the model family or the settings. Trimming back to the chosen 16 columns adds a further 0.0083, also 15 of 15 folds, so the small model is not a trade we made for explainability - it is the better model. The era-masked columns add " + FE.era + " (spread 0.0018, 12 of 15) and do not pass our own rule. We keep them because the raw data supports them and the era model needs them, and we label them instead of counting the gain. Reading right: six changes we tested and dropped." });
  s.addNotes("This is the slide that answers whether the feature work paid. Same model family, same settings, same fifteen folds at every step, so the only thing that changes is which columns the model sees. The lesson is the second step: summing the driver table is worth four hundred basis points, more than everything else we did put together. The fourth step surprised us. Taking nine weak policy columns out and putting the ZIP region in gains another eighty basis points, in fifteen folds out of fifteen. So the sixteen-variable model is not a trade of accuracy for explainability. It is simply better. The fifth step, the era-masked columns, does not pass our noise bar on AUC alone. We kept it for the reasons on the last slide, and we flag it here instead of quietly counting the gain. On the right are six changes that failed, including two we were sure about.");
}

pres.addSection({ title: "Models" });

// -- 8. Models tried -----------------------------------------------------
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Models" });
  head(s, "The models we tried, and the one we chose",
    "Each model was tried to answer one question. The AUC column is the mean over the same 15 folds, so the rows are comparable.");

  const HDR = { fill: { color: HEX.dk2 }, color: "FFFFFF", bold: true, fontSize: 11.5 };
  const rows = [
    [{ text: "What we tried", options: HDR }, { text: "Why we tried it", options: HDR },
     { text: "AUC on the 15 folds", options: HDR }, { text: "Verdict", options: HDR }],
    ["Logistic regression, raw columns", "A straight line, to set the floor",
     "0.6132", "Beaten by trees"],
    ["XGBoost, same raw columns", "Conversion bends and steps; trees fit that",
     "0.6741", "Kept the family"],
    ["CatBoost, chosen 16 features", "Handles ZIP, state and carrier without one-hot",
     "0.7021", "Best single model"],
    ["One CatBoost per period", "The two markets may want different splits",
     "0.7005", "Kept in the average"],
    ["EBM glassbox", "We can show a partner the shape of each effect",
     "0.6952", "Kept in the average"],
    ["Average of the four, by rank", "Their errors differ, so the errors cancel",
     "0.7050, 14 of 15 folds", "Final model"],
    ["A fitted combiner instead", "Learned weights might beat equal ones",
     "+0.0012 once, lost the next test", "Rejected"],
  ];
  const body = rows.map((r, i) => r.map((c, j) => (typeof c === "string"
    ? { text: c, options: { fontSize: 10.5, color: j === 3 ? HEX.dk2 : HEX.accent4,
        bold: j === 3, fill: { color: i % 2 ? "FFFFFF" : HEX.lt2 } } }
    : c)));
  s.addTable(body, { x: M, y: 1.72, w: CW, colW: [3.05, 3.55, 2.60, 2.893],
    rowH: 0.40, border: { type: "solid", color: "DDE3EE", pt: 0.5 },
    valign: "middle", margin: 6, autoPage: false, objectName: "model-table" });

  subhead(s, "Why we average, with equal weights", { x: M, y: 5.12, w: 5.9, size: 14,
    nameKey: "why" });
  bullets(s, { x: M, y: 5.48, w: 5.9, h: 1.44, fontSize: 10.5, nameKey: "why", items: [
    "The four members agree 0.880 to 0.959 on rank. Close enough to be right, different enough to cancel each other's errors.",
    "Equal weights have nothing to fit, so there is nothing extra to overfit. The average beats the best single model in 14 of 15 folds.",
    "The EBM is the weakest member at 0.6952 and we keep it, because it is the one we can explain to a business partner.",
  ]});
  subhead(s, "Also tried, and dropped", { x: 6.82, y: 5.12, w: 5.9, size: 14,
    nameKey: "also" });
  para(s, "RealMLP neural network, random forest, a GBM with monotonic constraints, logistic regression with splines, two-level stacking, a ranking objective, one model per year instead of two periods, and seed-averaged bagging.\n\nNone of them beat the four-model average on the same folds, so none of them is in it. We report the whole list rather than only the winners.",
    { x: 6.82, y: 5.48, w: 5.9, h: 1.44, size: 10.5, nameKey: "also" });
  s.addNotes("Here is every model we tried and why, not just the one that won. We started with logistic regression to set a floor, and trees beat it by six points, which told us the relationships bend. CatBoost is the best single model because most of our features are categorical. The era-split model and the glassbox model are both weaker alone, and both stay in the average, because they make different mistakes. The final model is an equal-weight average of the four, by rank. Note the last row. A fitted combiner won once by twelve ten-thousandths and lost the next test, so we kept the rule with nothing to fit. On the right is everything that did not make it, including a neural network, stacking and bagging.");
}

pres.addSection({ title: "Errors and value" });

// -- 9. Error analysis ---------------------------------------------------
{
  const s = pres.addSlide({ masterName: "FIGURE", sectionTitle: "Errors and value" });
  head(s, "Where the model is wrong",
    "7 in 10 of the quotes we rank in the top decile do not buy, and 817 buyers sit in the bottom half. We looked at who they are.");
  figure(s, "fig_x1_error", { y: 1.60, maxH: 3.92 });
  figNote(s, "Out-of-fold scores, repeat 1 of 3 of the frozen split  ·  profile values indexed to the average quote in the whole book  ·  Brier score 0.0930, and 9 of 10 probability bins sit on the diagonal inside their 95% Wilson interval",
    { x: M, y: 5.56, w: CW, nameKey: "err" });
  takeaway(s, { x: M, y: 5.92, w: CW, h: 1.0, nameKey: "err",
    text: "The first failure is invisible, and it is the one that matters. The 2,093 top-decile quotes that did not buy look the same as the 857 that did: median premium 2,589 against 2,596 dollars, educated share 0.709 against 0.704, credit score 677.4 against 677.5. The model has already used everything this file holds about them. What separates a buyer from a shopper at the top of the score is not in the data. The second failure is plain to see. The 817 buyers we rank in the bottom half pay 15% more than the average quote, with a 0.36 educated share against 0.46 for the whole book, and they bought anyway. The model reads price as a deterrent, and these people ignored it." });
  s.addNotes("Error analysis, and this is the most useful slide for the business. Seven in ten of our top-decile quotes do not buy, so we asked who they are. The answer is the left panel. They are the same as the ones who did buy, on every attribute in the file: premium within seven dollars, education within half a point, credit within one point. That is not something we can fix by tuning. It is a missing variable, and it tells you exactly what to ask for, which is the competitor's price. The middle panel says the old price-driven market is the harder one to rank, point six nine three against point seven two two. The right panel is the check that we are not fooling ourselves: the model stays calibrated inside both periods.");
}

// -- 10. Value, limits, next ---------------------------------------------
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Errors and value" });
  head(s, "What it is worth, its limits, and what is next",
    "Out of fold on 29,496 quotes, so these are the numbers a pilot should expect, not a backtest.");
  figure(s, "fig_m2_decile_lift", { y: 1.62, maxH: 2.46, maxW: 6.5, x: M });
  figNote(s, "Deciles fall from 2.60x to 0.24x with no inversions, which is what makes the score usable as a work queue",
    { x: M, y: 4.18, w: 6.5, nameKey: "lift" });
  para(s, "What to do with it: work the quote book in score order. The same sales hours reach 42% of all buyers in 20% of the calls, with no new data and no new systems.",
    { x: M, y: 4.52, w: 6.5, h: 0.52, nameKey: "act" });
  factList(s, { x: M, y: 5.18, w: 6.5, labelW: 2.3, rowH: 0.40, fontSize: 11.5,
    nameKey: "work", rows: [
      ["Top decile", "2,950 quotes, 857 buyers, 29.1% buy, 2.60x lift"],
      ["Top two deciles", "20% of the book holds 42% of all buyers, at 23.6%"],
      ["Quotes per sale", "3.4 in score order, against 8.9 in arrival order"],
      ["Bottom three deciles", "356 buyers in 8,849 quotes: automate, do not call"],
    ]});

  subhead(s, "What the model cannot do", { x: 7.5, y: 1.70, w: 5.22, size: 14,
    color: C.accent1, nameKey: "lim" });
  bullets(s, { x: 7.5, y: 2.04, w: 5.22, h: 1.52, fontSize: 10.5, nameKey: "lim", items: [
    "It cannot tell a top-decile buyer from a top-decile shopper. That is a missing variable, not a tuning problem.",
    "Driver education is our largest driver after 2017 and a known income and race proxy. Dropping all six regulated groups costs 0.0204 AUC. We priced that trade; we did not make it.",
    "A third market shift would not announce itself. The data is synthetic too, so the effect sizes are not market estimates.",
  ]});
  subhead(s, "The data we would ask for", { x: 7.5, y: 3.66, w: 5.22, size: 14,
    nameKey: "ask" });
  bullets(s, { x: 7.5, y: 4.00, w: 5.22, h: 1.12, fontSize: 10.5, nameKey: "ask", items: [
    "The best competing quote, and what the customer pays today. Price only predicts conversion against the alternative.",
    "The deductible and limits actually chosen. We have only a three-level package label.",
    "Whatever changed on 1 January 2017. We can measure it, but we cannot name it.",
  ]});
  subhead(s, "What we would try next", { x: 7.5, y: 5.22, w: 5.22, size: 14,
    nameKey: "next" });
  bullets(s, { x: 7.5, y: 5.58, w: 5.22, h: 1.30, fontSize: 10.5, nameKey: "next", items: [
    "Separate settings for each period, not only era-masked columns.",
    "Out-of-fold target encoding on the full ZIP, not the 3-digit region.",
    "A discount uplift model: does a discount change the decision, or only mark who would buy anyway.",
    "A monitor on the decile chart, to catch the next market shift early.",
  ]});
  s.addNotes("What it is worth, and what it cannot do. The decile chart falls from two point six times the base rate to a quarter of it, with no inversions, which matters more in operations than the AUC does, because a sales team can be handed a decile and it behaves. The number to take away is three point four quotes worked per policy sold, against eight point nine in arrival order. On the right, three honest limits. The first is the one we would want a business and legal conversation about before any of this ships. Then the data we would ask for, which comes straight out of the error analysis: the competitor's price is the missing variable, not a wish. And four things we would do next with more time. The one we would start with is the discount uplift model, because it answers a question this model cannot: whether a discount changes the decision or only marks who was going to buy anyway.");
}

// ---------------------------------------------------------------- write
(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
