/* Travelers UMC 2026 - the presentation deck. 10 slides, 12 minutes.
   Short bullets only. Every figure is a plot from the project's own scripts. */
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(path.join(
  "C:", "Users", "HP", ".claude", "skills", "synced",
  "1740e1a2-bbf7-4417-89df-dad4c3b33435_d15c777f-4ac7-4f30-bcf3-6c374d93c3b2",
  "pptx", "scripts", "apply_theme.js"));

const DECK = path.resolve(__dirname, "..");
const FIG = path.join(DECK, "figures");
const NEWFIG = path.join(DECK, "ppt10", "figures");
const TAB = path.join(DECK, "ppt10", "tables");
const OUT = path.join(DECK, "Travelers_UMC_2026_Presentation.pptx");

const csv = (name) => {
  const lines = fs.readFileSync(path.join(TAB, name), "utf8").trim().split(/\r?\n/);
  const head = lines[0].split(",");
  return lines.slice(1).map((l) => {
    const cells = l.match(/("([^"]|"")*"|[^,]*)(,|$)/g).map((c) => c.replace(/,$/, "").replace(/^"|"$/g, ""));
    return Object.fromEntries(head.map((h, i) => [h, cells[i]]));
  });
};
const MODELS = csv("model_summary.csv");
const byModel = (m) => MODELS.find((r) => r.model === m);
const num = (v, d = 4) => Number(v).toFixed(d);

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
pres.title = "Who should sales call first";
pres.subject = "Travelers University Modeling Competition 2026";

const C = pres.SchemeColor;
const W = 13.333, H = 7.5;
const M = 0.62;
const CW = W - 2 * M;
const T = {
  title: { x: M, y: 0.34, w: CW, h: 0.58, fontSize: 30, bold: true, valign: "top" },
  kicker: { x: M, y: 0.97, w: CW, h: 0.40, fontSize: 13, valign: "top" },
};

const footerBits = (dark) => ([
  { text: { text: "Team Uconn_Data_Science  ·  Travelers UMC 2026", options: {
      x: M, y: H - 0.40, w: 6.0, h: 0.26, fontSize: 9, color: dark ? C.accent6 : C.accent4,
      align: "left", isTextBox: true, margin: 0 } } },
]);
const pageNum = () => ({ x: W / 2 - 0.3, y: H - 0.40, w: 0.6, h: 0.26, fontSize: 9,
  color: HEX.accent4, align: "center" });

pres.defineSlideMaster({
  title: "TITLE_DARK", background: { color: C.text2 },
  objects: [{ placeholder: { options: { name: "title", type: "title", x: M, y: 1.80, w: CW,
    h: 0.92, fontSize: 46, bold: true, color: C.background1, align: "left", valign: "top",
    margin: 0 }, text: "" } }],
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

// ---------------------------------------------------------------- helpers
function head(slide, title, kicker) {
  slide.addText(title, { placeholder: "title", ...T.title, color: C.text2, align: "left",
    margin: 0, objectName: "slide-title" });
  if (kicker) {
    slide.addText(kicker, { ...T.kicker, color: C.accent4, align: "left", isTextBox: true,
      margin: 0, objectName: "slide-kicker" });
  }
}
function subhead(slide, text, { x, y, w, size = 14, color = C.text2, nameKey }) {
  slide.addText(text, { x, y, w, h: 0.30, fontSize: size, bold: true, color, align: "left",
    isTextBox: true, margin: 0, objectName: "sub-" + nameKey });
}
/** Short bullets. Each one is a complete sentence on its own. */
function bullets(slide, items, { x, y, w, h, size = 13, color = C.text1, valign, nameKey }) {
  slide.addText(items.map((t) => ({ text: t, options: { bullet: { code: "2022" }, breakLine: true } })),
    { x, y, w, h, fontSize: size, color, align: "left", isTextBox: true, margin: 0,
      ...(valign ? { valign } : {}),
      lineSpacingMultiple: 1.10, paraSpaceAfter: 9, objectName: "bul-" + nameKey });
}
/** A bold claim with one grey line of evidence under it. */
function claim(slide, { x, y, w, n, text, evidence, nameKey }) {
  if (n) {
    slide.addText(String(n), { x, y: y - 0.05, w: 0.36, h: 0.40, fontSize: 22, bold: true,
      color: C.accent1, align: "left", isTextBox: true, margin: 0, objectName: "cn-" + nameKey });
  }
  const dx = n ? 0.40 : 0;
  slide.addText(text, { x: x + dx, y, w: w - dx, h: 0.28, fontSize: 14, bold: true,
    color: C.text2, align: "left", isTextBox: true, margin: 0, objectName: "ct-" + nameKey });
  slide.addText(evidence, { x: x + dx, y: y + 0.28, w: w - dx, h: 0.30, fontSize: 11.5,
    color: C.accent4, align: "left", isTextBox: true, margin: 0, objectName: "ce-" + nameKey });
}
function statCard(slide, { x, y, w, h, value, label, sub, nameKey }) {
  slide.addShape(pres.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.06,
    fill: { color: C.background2 }, line: { color: C.background2, width: 0 },
    objectName: "card-" + nameKey });
  slide.addText(value, { x: x + 0.20, y: y + 0.12, w: w - 0.40, h: 0.52, fontSize: 28,
    bold: true, color: C.accent1, align: "left", isTextBox: true, margin: 0,
    objectName: "cv-" + nameKey });
  slide.addText(label, { x: x + 0.20, y: y + 0.64, w: w - 0.40, h: 0.36, fontSize: 12.5,
    bold: true, color: C.text2, align: "left", isTextBox: true, margin: 0,
    objectName: "cl-" + nameKey });
  slide.addText(sub, { x: x + 0.20, y: y + 1.02, w: w - 0.40, h: 0.44, fontSize: 10.5,
    color: C.accent4, align: "left", isTextBox: true, margin: 0, lineSpacingMultiple: 1.04,
    objectName: "cs-" + nameKey });
}
const IMG = {
  fig_q1_data: [2021, 679, true], fig_q9_vehicles: [2020, 679, true],
  fig_q11_noise: [1460, 618, true], fig_join_example: [2428, 698, true],
  fig_callnote: [1318, 911, true],
  fig_e2_regime_evidence: [2691, 1159, false], fig_v2_group_importance: [2058, 1453, false],
  fig_v1_parsimony: [2033, 1160, false], fig_a1_ablation: [3503, 1071, false],
  fig_m2_decile_lift: [2728, 1183, false], fig_x1_error: [3162, 1108, false],
};
function figure(slide, name, { y, maxH, maxW = CW, x = null } = {}) {
  const [pw, ph, isNew] = IMG[name];
  const r = pw / ph;
  const h = Math.min(maxH, maxW / r);
  const w = h * r;
  const px = x === null ? (W - w) / 2 : x;
  slide.addImage({ path: path.join(isNew ? NEWFIG : FIG, name + ".png"), x: px, y, w, h,
    objectName: "figure-" + name });
}
const HDR = { fill: { color: HEX.dk2 }, color: "FFFFFF", bold: true, fontSize: 10.5 };
function table(slide, rows, { x, y, w, colW, fontSize = 11, rowH = 0.34, nameKey }) {
  const body = rows.map((r, i) => r.map((c) => (typeof c === "string"
    ? { text: c, options: { fontSize, color: i === 0 ? "FFFFFF" : HEX.dk1,
        fill: { color: i === 0 ? HEX.dk2 : (i % 2 ? "FFFFFF" : HEX.lt2) }, bold: i === 0 } }
    : c)));
  slide.addTable(body, { x, y, w, colW, rowH, border: { type: "solid", color: "DDE2EC", pt: 0.5 },
    align: "left", valign: "middle", margin: 5, autoPage: false, objectName: "tbl-" + nameKey });
}

// ================================================================ SLIDES

// -- 1 --------------------------------------------------------------------
{
  const s = pres.addSlide({ masterName: "TITLE_DARK" });
  s.addText("TRAVELERS UNIVERSITY MODELING COMPETITION 2026", { x: M, y: 1.06, w: CW, h: 0.32,
    fontSize: 12, bold: true, charSpacing: 1.6, color: C.accent1, align: "left",
    isTextBox: true, margin: 0, objectName: "eyebrow" });
  s.addText("Who should sales call first?", { placeholder: "title", x: M, y: 1.40, w: CW,
    h: 0.86, fontSize: 44, bold: true, color: C.background1, align: "left", margin: 0 });

  const cols = [
    ["The problem", [
      "Sales cannot follow up on every quote.",
      "Only 11% of quotes become a policy.",
      "The wrong 10% costs the same hours as the right 10%.",
      "We need a way to choose which 10%.",
    ]],
    ["What we deliver", [
      "Each quote gets a score between 0 and 1.",
      "The score is the chance that customer buys.",
      "We sort every quote from the highest score down.",
      "Sales decides who to call, not the model.",
    ]],
  ];
  cols.forEach(([title, items], i) => {
    const x = M + i * 6.30;
    s.addText(title, { x, y: 2.94, w: 5.70, h: 0.34, fontSize: 17, bold: true,
      color: C.accent1, align: "left", isTextBox: true, margin: 0, objectName: "colh" + i });
    s.addText(items.map((t) => ({ text: t, options: { bullet: { code: "2022" }, breakLine: true } })),
      { x, y: 3.32, w: 5.70, h: 2.50, fontSize: 16, color: C.background1, align: "left",
        isTextBox: true, margin: 0, lineSpacingMultiple: 1.14, paraSpaceAfter: 11,
        objectName: "colb" + i });
  });
  s.addText("Team Uconn_Data_Science  ·  University of Connecticut",
    { x: M, y: 6.58, w: CW, h: 0.32, fontSize: 11, color: C.accent6, align: "left",
      isTextBox: true, margin: 0, objectName: "title-foot" });
  s.addNotes("45 seconds. Our job was not to guess who buys. No model can do that. The problem is " +
    "capacity. BlueShell sends out far more quotes than the sales team can follow up on, and only " +
    "eleven percent of quotes become a policy. The sales hours are fixed, so calling the wrong ten " +
    "percent costs exactly as much as calling the right ten percent. We needed a way to choose which " +
    "ten percent. What we built gives every quote a score between zero and one, and that score is the " +
    "chance that this customer buys. We sort every quote from the highest score down. The model does " +
    "not decide anything, and it never says this quote converts. Sales decides who to call.");
}

// -- 2 --------------------------------------------------------------------
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  head(s, "How we joined the three tables",
    "Only the policy table says who bought. 29,496 quotes with the answer, 2015 to 2018, plus a 7,375-quote holdout.");
  figure(s, "fig_join_example", { y: 1.32, maxH: 3.00 });
  const s2cols = [
    ["What we did", [
      "We collect each quote's rows together and summarise them into columns.",
      "For ages we keep the average, the youngest and the oldest.",
      "For yes-or-no facts we keep the fraction: 1 of 3 graduated.",
      "We count the cars listed, because the policy field disagrees in 79.6% of quotes.",
    ]],
    ["Why we did it", [
      "Matching the rows directly would pair every driver with every car.",
      "This quote has 3 drivers and 4 cars, so it becomes 12 rows.",
      "The second risk is the average: age 25 hides a range of 17 to 40.",
    ]],
    ["Why it matters", [
      "One sale would then be counted 12 times.",
      "Two households can share the same average age and still be very different.",
      "With a driver under 25, 10.6% of quotes become policies; without one, 15.4%.",
      "Driver ages span more than 20 years in 41% of all quotes.",
    ]],
  ];
  s2cols.forEach(([title, items], i) => {
    const x = M + i * 4.1465;
    subhead(s, [
      { text: String(i + 1), options: { color: C.accent1, bold: true } },
      { text: "   " + title, options: { color: C.text2, bold: true } },
    ], { x, y: 4.48, w: 3.80, size: 13, nameKey: "s2h" + i });
    bullets(s, items, { x, y: 4.82, w: 3.80, h: 2.05, size: 11.5, valign: "top",
      nameKey: "s2b" + i });
  });
  s.addNotes("70 seconds. Three tables. Only the policy table says who bought, and it holds one row " +
    "per quote. The driver and vehicle tables hold many rows each. Take this real quote on the left. " +
    "Three drivers, aged forty, seventeen and eighteen, and four cars. " +
    "WHAT WE DID: we group each table by the quote and attach every summary as a column, so the row " +
    "count never changes. For numbers like age we keep the average and both ends. For yes or no " +
    "facts, like a degree, we keep the fraction, one of three here. And we count the cars actually " +
    "listed rather than the policy field. " +
    "WHY: two reasons. First, a raw join pairs every driver with every car, so this one quote would " +
    "become twelve rows and all twelve would say the customer bought. Second, the average on its own " +
    "is misleading. The average age here is twenty five, and there is no twenty five year old in the " +
    "household. It is forty, seventeen and eighteen. " +
    "WHY IT MATTERS: the second one is measured. Among households whose average age falls between " +
    "thirty and forty five, so the average looks the same, those with a driver under twenty five " +
    "convert at ten point six percent and those without at fifteen point four. Six thousand nine " +
    "hundred quotes against four thousand four hundred. That is nearly five points the average " +
    "throws away, and ages span more than twenty years in forty one percent of all quotes. " +
    "IF ASKED about other joins: keeping only the first driver loses the household; one column per " +
    "driver leaves two thirds of the cells empty, since quotes carry one to six drivers; and joining " +
    "raw with row weights fixes the double counting but still shows the model one driver at a time, " +
    "so it can never see the oldest driver or the share with degrees. We considered those three, we " +
    "did not run them. The one raw value we do keep is the primary car's make.");
}

// -- 3 --------------------------------------------------------------------
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  head(s, "The one field we refused to use",
    "A call note on 15,184 of the 22,122 training quotes. Validation and holdout have none.");
  table(s, [
    [{ text: "What we checked", options: HDR }, { text: "What we found", options: HDR }],
    ["When does a note exist?", "Exactly when credit is 600 or more. 0 exceptions in 22,122."],
    ["Do noted quotes convert better?", "12.4% against 8.4%. The credit split gives the same two numbers."],
    ["Does the note leak the answer?", "No. Buyers and non-buyers get identical wording."],
    ["Does it quote the premium?", "It repeats the quoted amount to the dollar, 7,889 of 7,889."],
    ["Are the objections new facts?", "Each fires only when a column we already hold says so. 0 violations."],
    ["Is it in the holdout?", "No. It exists only in the training file."],
    ["Does it help if used anyway?", "No. As flags it changed nothing: −0.0004 over 9 of 15 folds."],
  ], { x: M, y: 1.52, w: 7.10, colW: [2.35, 4.75], fontSize: 10, rowH: 0.46, nameKey: "s3" });
  figure(s, "fig_callnote", { y: 1.52, maxH: 3.72, x: 8.05, maxW: 4.67 });
  subhead(s, "What we did about it", { x: M, y: 5.44, w: 6.00, nameKey: "s3h1" });
  bullets(s, [
    "We dropped the field, then tested its rules anyway.",
    "The gain is smaller than our fold-to-fold noise.",
    "The note only repeats the credit score we already hold.",
  ], { x: M, y: 5.78, w: 6.00, h: 1.20, size: 12, valign: "top", nameKey: "s3a" });
  subhead(s, "What the notes are still worth", { x: 7.20, y: 5.44, w: 5.52, nameKey: "s3h2" });
  bullets(s, [
    "7,905 quotes said the price was too high.",
    "3,618 named a lienholder, 3,499 wanted to bundle.",
    "That is a report for the business, with no model.",
  ], { x: 7.20, y: 5.78, w: 5.52, h: 1.20, size: 12, valign: "top", nameKey: "s3b" });
  s.addNotes("80 seconds. This is the slide about discipline. The training file carries a free-text " +
    "call note on fifteen thousand of twenty two thousand quotes, and quotes with a note convert at " +
    "twelve point four percent against eight point four. That looks like a gift, and most teams would " +
    "build a text model on it. We audited it instead, and every line of that table is a check we ran. " +
    "The note exists exactly when the credit score is six hundred or more. Zero exceptions in either " +
    "direction across twenty two thousand rows. So split the data by the note and you get twelve four " +
    "and eight four; split it by credit and you get the same two numbers. The chart on the right is " +
    "that result. The signal was the credit score we already had. " +
    "We also checked the obvious leakage routes. Every note contains the words Why not bound whether " +
    "the customer bought or not, so it does not encode the answer. The price objection repeats the " +
    "quoted premium to the dollar, seven thousand eight hundred and eighty nine times out of seven " +
    "thousand eight hundred and eighty nine. And each objection fires only when a column we already " +
    "hold is true: a lienholder only when a car is loaned or leased, extra drivers only at three or " +
    "more, catastrophe only in zone four or above. Zero violations on all four. " +
    "Then the decisive one: the field is not in the holdout at all, so even real signal would be " +
    "unusable. We still tested it, turning the rules into explicit flags on the same fifteen folds. " +
    "Minus four ten-thousandths, nine folds of fifteen. It fails our rule. " +
    "We end on what the notes are worth anyway. They are a tidy list of why customers said no, and " +
    "that needs no model at all.");
}

// -- 4 --------------------------------------------------------------------
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  head(s, "The market changed on 1 January 2017",
    "Observed conversion rates. No model involved. Premium quintiles are cut inside each period.");
  figure(s, "fig_e2_regime_evidence", { y: 1.44, maxH: 3.95 });
  bullets(s, [
    "Before 2017, cheap quotes converted 16.0%, expensive ones 5.4%.",
    "After 2017, cheap quotes converted 12.0%, expensive ones 8.9%.",
    "Educated households buy 3.8 times more after 2017, 1.8 before.",
    "Volume fell 57% that same month, abruptly, not gradually.",
  ], { x: M, y: 5.50, w: 5.90, h: 1.42, valign: "top", nameKey: "s4a" });
  bullets(s, [
    "We split on one date only: 1 January 2017.",
    "The all-college group is mostly single-driver households.",
    "The data is synthetic, so this may be by design.",
    "A pivot table on the raw data reproduces this.",
  ], { x: 6.92, y: 5.50, w: 5.80, h: 1.42, valign: "top", nameKey: "s4b" });
  s.addNotes("100 seconds. This is our main finding and there is no model in it. These are observed " +
    "conversion rates in bins, and the premium quintiles are cut inside each period, so we are not " +
    "comparing different price levels. Before 2017 conversion falls ten and a half points across the " +
    "premium range. After 2017 the same range moves it three. Education runs the other way: one point " +
    "eight fold becomes three point eight fold, and it peaks at twenty six percent. We lead with this " +
    "because you can check it in a pivot table without trusting our code.");
}

// -- 5 --------------------------------------------------------------------
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  head(s, "The features we built, and why",
    "Four ideas about how households buy. Each started as a hypothesis.");
  const cl = [
    ["Buying is a household decision.", "We summarise every driver into 12 household columns."],
    ["Count the cars actually listed.", "We count vehicle rows per quote, not the policy field."],
    ["A premium means nothing alone.", "We added price per car beside the quoted premium."],
    ["One model, two markets.", "Price and education each get a column per period, 4 in all."],
  ];
  cl.forEach(([t, e], i) => claim(s, { x: M, y: 1.66 + i * 0.92, w: 6.00, n: i + 1,
    text: t, evidence: e, nameKey: "s5" + i }));
  figure(s, "fig_v2_group_importance", { y: 1.58, maxH: 4.15, x: 7.20, maxW: 5.52 });
  bullets(s, [
    "AUC runs from 0.5 for guessing to 1.0 for perfect.",
    "Shuffling household age costs 0.0331 AUC, more than any group.",
    "Price ranks fifth of 31 groups. Only 11 groups survived.",
  ], { x: M, y: 5.50, w: 6.00, h: 0.90, nameKey: "s5b" });
  s.addNotes("75 seconds. Four features we wrote by hand, each from a reason. The first three are about " +
    "reading the household rather than the policy record: who is on the quote, how many cars are really " +
    "listed, and what the premium actually buys. The fourth is the one to remember. Instead of adding a " +
    "year variable and hoping the model finds the interaction, we gave it a price column that is empty " +
    "after 2016 and another that is empty before 2017. One model, two markets. The chart ranks the " +
    "variable groups by how much AUC is lost when the whole group is shuffled. Household age is first. " +
    "Price is fifth.");
}

// -- 6 --------------------------------------------------------------------
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  head(s, "From 52 raw columns down to 16 features",
    "Each rule was written down before it was run.");
  const cl = [
    ["Write the hypothesis first.", "We wrote why it should matter, and which way."],
    ["Remove what cannot be used.", "We removed 9 columns: IDs, constants, leakage, copies."],
    ["Test each variable alone.", "We scored each variable against a randomly shuffled copy."],
    ["Keep the smallest set that ties.", "Any set within 1 standard error of the best ties."],
  ];
  cl.forEach(([t, e], i) => claim(s, { x: M, y: 1.66 + i * 0.92, w: 6.20, n: i + 1,
    text: t, evidence: e, nameKey: "s6" + i }));
  figure(s, "fig_v1_parsimony", { y: 1.58, maxH: 3.30, x: 7.30, maxW: 5.42 });
  bullets(s, [
    "The best setting keeps 12 groups; 11 survived every fold.",
    "8 features never beat their own shuffled score.",
    "Adding all 27 back to the final model cost 0.0026 AUC.",
  ], { x: M, y: 5.44, w: 6.20, h: 1.20, valign: "top", nameKey: "s6b" });
  bullets(s, [
    "Dropping gender, marital, education, credit, ZIP, age costs 0.0204 AUC.",
    "We measured the cost. Dropping them is a business decision.",
  ], { x: 7.30, y: 5.16, w: 5.42, h: 1.20, size: 12, valign: "top", nameKey: "s6c" });
  s.addNotes("75 seconds. The order matters more than the method. We wrote a hypothesis for each " +
    "candidate before testing it, so nothing got in because the data liked it. We dropped nine columns " +
    "on sight and logged why. We tested each variable alone, including against its own shuffled version, " +
    "which is the honest noise check. Then we took the smallest group set within one standard error of " +
    "the best. Sixteen features. Going to all forty three moves AUC by fifteen ten thousandths, which is " +
    "noise. The line at the bottom right is the uncomfortable one: the six regulated variable groups are " +
    "worth about two points of AUC, and that trade is not ours to make. " +
    "IF ASKED about missing data: we never had to drop anything for it. Our rule was to drop any column " +
    "more than half empty and it never fired. Of twenty seven policy columns the worst real candidate is " +
    "prior carrier at ten percent, then coverage package at under two. Categories get a MISSING level and " +
    "the numbers stay blank, which CatBoost handles directly.");
}

// -- 7 --------------------------------------------------------------------
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  head(s, "What the feature work was worth",
    "The same CatBoost settings and the same 15 folds at every step. Only the columns change.");
  figure(s, "fig_a1_ablation", { y: 1.46, maxH: 3.66 });
  bullets(s, [
    "Driver summaries added 0.0423 AUC, and helped all 15 folds.",
    "The listed car count added 0.0101 AUC, helping all 15 folds.",
    "Cutting to 16 features added 0.0083 AUC, helping all 15 folds.",
    "The feature work gained 0.0619 AUC in total.",
  ], { x: M, y: 5.26, w: 6.00, h: 1.50, valign: "top", nameKey: "s7a" });
  bullets(s, [
    "Price and education get a column per period: 16 features, 20 columns.",
    "Those 4 columns add 0.0011, below our rule, but encode 2017.",
    "Blending the 4 models added only 0.0028 on top.",
  ], { x: 6.92, y: 5.26, w: 5.80, h: 1.50, valign: "top", nameKey: "s7b" });
  s.addNotes("75 seconds. This slide answers whether the feature work paid. Same model family, same " +
    "settings, same fifteen folds at every step, so the only thing that changes is which columns the " +
    "model sees. The lesson is the second bar: summarising the driver table is worth four hundred basis " +
    "points, more than everything else put together. The fourth bar surprised us. Taking nine weak " +
    "policy columns out and putting the ZIP region in gains another eighty basis points, in fifteen " +
    "folds out of fifteen. So the sixteen feature model is not accuracy traded for explainability. It " +
    "is simply better. The fifth bar is the one to be straight about. We give price and education a " +
    "column for each period, which takes the sixteen features to twenty columns. It gains about one " +
    "ten thousandth and wins only twelve folds of fifteen, so it fails our own rule. We kept it " +
    "because it writes the two thousand seventeen finding into the model and costs nothing, and we " +
    "are telling you it failed rather than hiding it. On the right are six changes we tested and dropped.");
}

// -- 8 --------------------------------------------------------------------
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  head(s, "The models we tried, and how we tested them",
    "Each model answers one question. The AUC column is the mean over the same 15 folds.");
  const rows = [
    [{ text: "Model", options: HDR }, { text: "Why we tried it", options: HDR },
     { text: "AUC", options: HDR }],
    ["Logistic regression", "It sets the floor with a straight line", "0.6132"],
    ["XGBoost", "Buying bends and steps, not a line", "0.7001"],
    ["CatBoost, 20 columns", "It reads ZIP, state and carrier as text", num(byModel("cb").auc_mean)],
    ["CatBoost, one per period", "The 2 markets need different splits", num(byModel("cb_era").auc_mean)],
    ["Explainable boosting", "It shows a partner every single effect", num(byModel("ebm").auc_mean)],
    ["Average of the four above", "Their mistakes cancel, and nothing is fitted", num(byModel("blend_rank").auc_mean)],
  ];
  table(s, rows, { x: M, y: 1.60, w: 6.30, colW: [1.80, 3.20, 1.30], rowH: 0.42, nameKey: "s8" });
  bullets(s, [
    "Trees beat logistic regression by 0.089 AUC.",
    "The 4-model average wins in 14 of 15 folds.",
    "A fitted combiner did worse, so we kept equal weights.",
  ], { x: M, y: 4.80, w: 6.30, h: 1.60, valign: "top", nameKey: "s8b" });
  figure(s, "fig_q11_noise", { y: 1.58, maxH: 2.40, x: 7.20, maxW: 5.52 });
  subhead(s, "How we avoided overfitting", { x: 7.20, y: 4.14, w: 5.52, nameKey: "s8h" });
  bullets(s, [
    "We fixed the fold split before running any experiment.",
    "The feature choice is re-made inside all 15 folds.",
    "Nothing drifts between train and holdout: 0.021 at worst.",
    "A gain counts only if it beats its own fold-to-fold variation.",
  ], { x: 7.20, y: 4.50, w: 5.52, h: 1.95, valign: "top", nameKey: "s8c" });
  s.addNotes("90 seconds. Every model we tried and why, not just the winner. Logistic regression sets " +
    "the floor and trees beat it by nearly nine points, which tells us the relationships bend. CatBoost is the " +
    "best single model because most of our features are categorical. The era model and the glassbox are " +
    "both weaker alone and both stay in the average, because they make different mistakes. On the right " +
    "is how we tested. One split, fixed before the first experiment, so every comparison is paired fold " +
    "against matching fold. The variable ranking runs inside each outer fold, so the feature choice is " +
    "cross-validated too. The chart shows why we never compare two single numbers: the same model " +
    "scores anywhere from point six eight eight to point seven two six depending on the fold. So every " +
    "comparison is paired, and a step has to beat the spread of its own fold differences. That is the " +
    "rule we held ourselves to. One more thing that makes random folds fair here: nothing drifts " +
    "between the training rows and the holdout. The worst stability index across all forty three " +
    "columns is nought point oh two one. Note the holdout is a random sample of the same four years, " +
    "not a later period, so that says nothing about time. It is the rule we held ourselves " +
    "to, including when it cost us a result we liked.");
}

// -- 9 --------------------------------------------------------------------
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  head(s, "What it is worth to the business",
    "Out of fold on 29,496 quotes. These are the numbers a pilot should expect.");
  figure(s, "fig_m2_decile_lift", { y: 1.46, maxH: 3.40 });
  bullets(s, [
    "The top 10% is 2,950 quotes and converts at 29.1%.",
    "The top 10% holds 26% of all 3,296 buyers.",
  ], { x: M, y: 5.08, w: 6.00, h: 1.30, valign: "top", nameKey: "s9a" });
  bullets(s, [
    "The top 20% of quotes holds 42% of buyers.",
    "The bottom 30% holds 356 buyers in 8,849 quotes.",
    "The bottom 30% is worth automating, not calling.",
  ], { x: 6.92, y: 5.08, w: 5.80, h: 1.30, valign: "top", nameKey: "s9b" });
  subhead(s, "What to do with it: work the highest-scoring quotes first.",
    { x: M, y: 6.46, w: CW, size: 14, color: C.accent1, nameKey: "s9h" });
  s.addNotes("75 seconds. This is the operations slide. The decile chart falls from two point six times " +
    "the base rate to a quarter of it, with no inversions, which matters more day to day than the AUC " +
    "does, because a sales team can be handed a decile and it behaves the same way every week. Note what " +
    "we are claiming and what we are not. We are saying where the buyers sit in our ranking: the top ten " +
    "percent of quotes holds eight hundred and fifty seven of the three thousand two hundred and ninety " +
    "six buyers. We are not claiming a call rate, because we never observed what a call does. That is " +
    "the uplift question, and it is on the last slide. Same sales hours, same data, no new systems.");
}

// -- 10 -------------------------------------------------------------------
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  head(s, "Where the model is wrong, and what we would ask for",
    "7 of every 10 quotes in our top 10% do not buy. We looked at who they are.");
  figure(s, "fig_x1_error", { y: 1.42, maxH: 2.96 });
  subhead(s, "What we found when we looked", { x: M, y: 4.54, w: 6.00, nameKey: "s10h1" });
  bullets(s, [
    "In our top 10%, buyers and non-buyers look identical.",
    "Their premiums differ by $7. Credit is 677 for both.",
    "That is a missing variable, not bad tuning.",
    "The 2015-16 market ranks worse: 0.693 against 0.722.",
    "Predicted and actual buying match in both periods.",
    "Education leads after 2017, and can stand for race.",
    "The data is synthetic, so real effects may differ.",
  ], { x: M, y: 4.84, w: 6.00, h: 2.10, size: 11.5, valign: "top", nameKey: "s10a" });
  subhead(s, "The data we would ask for, and what is next",
    { x: 6.92, y: 4.54, w: 5.80, nameKey: "s10h2" });
  bullets(s, [
    "We need the competitor's quote and their current premium.",
    "We need the deductible and limits the customer chose.",
    "We need to know what changed on 1 January 2017.",
    "Next, we would test whether a discount changes buying.",
    "Next, we would check the ranking holds every month.",
  ], { x: 6.92, y: 4.84, w: 5.80, h: 2.10, size: 11.5, valign: "top", nameKey: "s10b" });
  s.addNotes("75 seconds and then questions. This is the most useful slide for the business. Seven in " +
    "ten of our top decile quotes do not buy, so we asked who they are. The answer is the left panel. " +
    "They are the same as the ones who did buy, on every attribute in the file: premium within seven " +
    "dollars, education within half a point, credit within one point. That is not something we can fix " +
    "by tuning. It is a missing variable, and it tells you exactly what to ask for, which is the " +
    "competitor's price. Second weakness: driver education is our largest driver after 2017 and a known " +
    "income and race proxy, so that needs a business and legal conversation before any of this ships. " +
    "And one caveat we raise ourselves: we ran many experiments against one frozen split, so the true " +
    "out-of-sample AUC is probably a little below 0.7050.");
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
