// The 12 Misviz categories, shared by both pages, in the order of the API contract.
//
// "label" must match the text the API sends exactly. "plain" says the issue in a
// few everyday words (under each answer in Spot the issue). "explanation" defines the
// issue in plain words (results and How it works), "check" says what a reader
// can verify. "fixed" draws the same chart without the issue (How it works).
//
// The drawings are small SVG sketches. The "flag" class marks the problem in red.

const CATEGORIES = [
  {
    id: 1,
    label: "3d",
    name: "3D effects",
    plain: "the chart is drawn in 3D",
    explanation: "Depth or perspective can distort how large each bar, slice or area looks.",
    check: "Compare the printed values with the sizes you see, or look for a flat version of the chart.",
    drawing: `<path class="ink" d="M12 70H110"/><path class="soft" d="M22 70V44H40V70Z"/><path class="flag" d="M22 44L32 34H50L40 44ZM40 44L50 34V60L40 70Z"/><path class="soft" d="M64 70V28H82V70Z"/><path class="flag" d="M64 28L74 18H92L82 28ZM82 28L92 18V60L82 70Z"/>`,
    fixed: `<path class="ink" d="M12 70H110"/><path class="good" d="M22 70V44H40V70ZM64 70V28H82V70Z"/>`,
    fixedNote: "Flat bars: sizes can be compared directly.",
  },
  {
    id: 2,
    label: "discretized continuous variable",
    name: "Discretized continuous variable",
    plain: "smooth numbers cut into a few bands",
    explanation: "A continuous quantity is cut into categories, so values near a boundary can look more different than they are.",
    check: "See where the category boundaries fall and how close the original values are to them.",
    drawing: `<path class="ink" d="M12 10V70H110"/><path class="ink dash" d="M16 64C48 60 72 32 106 16"/><path class="flag line" d="M16 62H46V42H76V20H106"/>`,
    fixed: `<path class="ink" d="M12 10V70H110"/><path class="good line" d="M16 64C48 60 72 32 106 16"/>`,
    fixedNote: "The continuous values, without arbitrary cut-offs.",
  },
  {
    id: 3,
    label: "dual axis",
    name: "Dual axis",
    plain: "two different scales, left and right",
    explanation: "Two value axes with different scales share one chart. Where the lines cross or diverge may depend only on the chosen scales.",
    check: "Read each series against its own axis, and be careful with apparent correlations.",
    drawing: `<path class="ink" d="M14 10V70H106"/><path class="flag line" d="M106 10V70M102 18H110M102 34H110M102 52H110"/><path class="ink" d="M10 22H18M10 46H18"/><path class="ink" d="M22 58L48 44L72 48L98 24"/><path class="flag line" d="M22 26L48 36L72 30L98 54"/>`,
    fixed: `<path class="ink" d="M14 6V34H106M14 42V70H106"/><path class="ink" d="M20 28L46 20L72 22L100 10"/><path class="good line" d="M20 50L46 58L72 54L100 64"/>`,
    fixedNote: "Two panels, each with its own axis.",
  },
  {
    id: 4,
    label: "inappropriate axis range",
    name: "Inappropriate axis range",
    plain: "the axis range hides or blows up the change",
    explanation: "The axis covers a range so broad or so narrow that it hides or exaggerates the trend.",
    check: "Compare the axis limits with the smallest and largest values in the data.",
    drawing: `<path class="ink" d="M16 8V70H110"/><path class="ink" d="M20 60L42 56L64 59L86 54L106 57"/><path class="flag line" d="M62 12V46M57 12H67M57 46H67"/>`,
    fixed: `<path class="ink" d="M16 8V70H110"/><path class="good line" d="M20 58L42 34L64 48L86 18L106 36"/>`,
    fixedNote: "An axis range that fits the data.",
  },
  {
    id: 5,
    label: "inappropriate item order",
    name: "Inappropriate item order",
    plain: "the items are in a misleading order",
    explanation: "Items appear in an unusual order, such as dates out of sequence, which can suggest a trend that is not there.",
    check: "Read the labels in order, then picture the chart in its natural order.",
    drawing: `<path class="ink" d="M12 58H110"/><path class="soft" d="M20 58V40H40V58ZM50 58V28H70V58ZM80 58V14H100V58Z"/><g class="text small flagtext"><text x="30" y="73">Mar</text><text x="60" y="73">Jan</text><text x="90" y="73">Feb</text></g>`,
    fixed: `<path class="ink" d="M12 58H110"/><path class="good" d="M20 58V28H40V58ZM50 58V14H70V58ZM80 58V40H100V58Z"/><g class="text small"><text x="30" y="73">Jan</text><text x="60" y="73">Feb</text><text x="90" y="73">Mar</text></g>`,
    fixedNote: "Items in their natural order.",
  },
  {
    id: 6,
    label: "inappropriate use of line chart",
    name: "Inappropriate use of line chart",
    plain: "a line joins things that are not a sequence",
    explanation: "A line connects points with no natural sequence, such as separate categories, and implies a continuous change between them.",
    check: "Ask whether the space between two points means anything. If not, bars or dots may be clearer.",
    drawing: `<path class="ink" d="M12 58H110"/><path class="flag line" d="M28 44L60 18L92 36"/><g class="dot"><circle cx="28" cy="44" r="4"/><circle cx="60" cy="18" r="4"/><circle cx="92" cy="36" r="4"/></g><g class="text small"><text x="28" y="73">Cats</text><text x="60" y="73">Dogs</text><text x="92" y="73">Fish</text></g>`,
    fixed: `<path class="ink" d="M12 58H110"/><path class="good" d="M18 58V44H38V58ZM50 58V18H70V58ZM82 58V36H102V58Z"/><g class="text small"><text x="28" y="73">Cats</text><text x="60" y="73">Dogs</text><text x="92" y="73">Fish</text></g>`,
    fixedNote: "Separate categories as separate bars.",
  },
  {
    id: 7,
    label: "inappropriate use of pie chart",
    name: "Inappropriate use of pie chart",
    plain: "the slices are not parts of one whole",
    explanation: "The slices do not represent parts of a single whole, so a pie shape gives the wrong impression.",
    check: "Check that the slices add up to one meaningful total, and to 100% if percentages are shown.",
    drawing: `<circle class="soft" cx="60" cy="40" r="32"/><path class="ink" d="M60 40V8M60 40L87.7 56M60 40L32.3 56"/><g class="text small flagtext"><text x="76" y="33">60%</text><text x="44" y="33">70%</text><text x="60" y="64">50%</text></g>`,
    fixed: `<path class="ink" d="M12 64H110"/><path class="good" d="M20 64V22H40V64ZM50 64V30H70V64ZM80 64V38H100V64Z"/><g class="text"><text x="30" y="17">60%</text><text x="60" y="25">50%</text><text x="90" y="33">40%</text></g>`,
    fixedNote: "Answers that overlap, shown as bars.",
  },
  {
    id: 8,
    label: "inconsistent binning size",
    name: "Inconsistent binning size",
    plain: "groups of unequal width",
    explanation: "Values such as ages or years are grouped into ranges of unequal width, so the groups are hard to compare.",
    check: "Compare the width of each range before comparing their values.",
    drawing: `<path class="ink" d="M8 58H114"/><path class="soft" d="M12 58V40H32V58ZM36 58V32H56V58Z"/><path class="flag" d="M60 58V14H110V58Z"/><g class="text small"><text x="22" y="73">0–9</text><text x="49" y="73">10–19</text></g><g class="text small flagtext"><text x="90" y="73">20–60</text></g>`,
    fixed: `<path class="ink" d="M8 58H114"/><path class="good" d="M12 58V40H34V58ZM38 58V32H60V58ZM64 58V24H86V58ZM90 58V36H112V58Z"/><g class="text small"><text x="23" y="72">0–9</text><text x="49" y="72">10–19</text><text x="75" y="72">20–29</text><text x="101" y="72">30–39</text></g>`,
    fixedNote: "Ranges of equal width.",
  },
  {
    id: 9,
    label: "inconsistent tick intervals",
    name: "Inconsistent tick intervals",
    plain: "uneven steps between the axis labels",
    explanation: "Axis ticks are evenly spaced but the values next to them are not, which can distort the shape of the data.",
    check: "Read the tick values in sequence and check whether they follow a consistent step or a labelled scale.",
    drawing: `<path class="ink" d="M34 8V70H110"/><path class="flag line" d="M29 14H39M29 32H39M29 50H39M29 68H39"/><path class="ink" d="M40 62L62 48L82 34L104 18"/><g class="text flagtext end"><text x="25" y="18">100</text><text x="25" y="36">50</text><text x="25" y="54">10</text><text x="25" y="72">0</text></g>`,
    fixed: `<path class="ink" d="M34 8V70H110"/><path class="ink" d="M29 14H39M29 32H39M29 50H39M29 68H39"/><path class="good line" d="M40 62L62 48L82 34L104 18"/><g class="text end"><text x="25" y="18">75</text><text x="25" y="36">50</text><text x="25" y="54">25</text><text x="25" y="72">0</text></g>`,
    fixedNote: "Ticks with a constant step.",
  },
  {
    id: 10,
    label: "inverted axis",
    name: "Inverted axis",
    plain: "the axis runs upside down",
    explanation: "An axis runs opposite to the usual direction, so an increase can look like a decrease.",
    check: "Read the axis values to see which direction means more.",
    drawing: `<path class="ink" d="M34 8V70H110"/><path class="flag line" d="M34 14V62M28 55L34 64L40 55"/><path class="ink" d="M44 18L64 30L84 42L104 58"/><g class="text flagtext end"><text x="24" y="18">0</text><text x="24" y="68">100</text></g>`,
    fixed: `<path class="ink" d="M34 8V70H110"/><path class="good line" d="M34 62V14M28 21L34 12L40 21"/><path class="ink" d="M44 58L64 46L84 34L104 18"/><g class="text end"><text x="24" y="68">0</text><text x="24" y="18">100</text></g>`,
    fixedNote: "The axis grows upwards, as readers expect.",
  },
  {
    id: 11,
    label: "misrepresentation",
    name: "Misrepresentation",
    plain: "the shapes do not match the numbers",
    explanation: "Printed values do not match the size of the shapes that represent them.",
    check: "Compare the printed values with the relative size of the shapes.",
    drawing: `<path class="ink" d="M12 70H110"/><path class="soft" d="M26 70V24H50V70ZM70 70V50H94V70Z"/><g class="text flagtext"><text x="38" y="18">20</text><text x="82" y="44">40</text></g>`,
    fixed: `<path class="ink" d="M12 70H110"/><path class="good" d="M26 70V48H50V70ZM70 70V26H94V70Z"/><g class="text"><text x="38" y="42">20</text><text x="82" y="20">40</text></g>`,
    fixedNote: "Shapes in proportion to their values.",
  },
  {
    id: 12,
    label: "truncated axis",
    name: "Truncated axis",
    plain: "the axis does not start at zero",
    explanation: "The value axis does not start at zero, so differences can look larger than they are.",
    check: "Look at where the axis starts.",
    drawing: `<path class="ink" d="M34 8V70H110"/><path class="soft" d="M46 70V54H66V70ZM78 70V18H98V70Z"/><path class="flag line" d="M29 70H39"/><g class="text end"><text x="25" y="20">95</text></g><g class="text flagtext end"><text x="25" y="74">90</text></g>`,
    fixed: `<path class="ink" d="M34 8V70H110"/><path class="good" d="M46 70V24H66V70ZM78 70V18H98V70Z"/><g class="text end"><text x="25" y="20">95</text><text x="25" y="74">0</text></g>`,
    fixedNote: "The axis starts at zero.",
  },
];

// Finds a category from the text sent by the API.
function findCategory(label) {
  return CATEGORIES.find((category) => category.label === label);
}

// The anchor of a category on the How it works page, e.g. "truncated-axis".
function categorySlug(category) {
  return category.label.replace(/[^a-z0-9]+/g, "-");
}

// Builds the small drawing for a category; fixed = the version without the issue.
function createDrawing(category, fixed = false) {
  const box = document.createElement("div");
  box.className = fixed ? "drawing fixed" : "drawing";
  box.setAttribute("aria-hidden", "true");
  box.innerHTML = `<svg viewBox="0 0 120 80" focusable="false">${fixed ? category.fixed : category.drawing}</svg>`;
  return box;
}
