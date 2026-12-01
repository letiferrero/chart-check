// The 12 Misviz categories, shared by both pages, in the order of the API contract.
//
// "label" must match the text the API sends exactly. "explanation" is used on the
// How it works page: results show the explanation sent by the API instead.
//
// The drawings are small SVG sketches. The "flag" class marks the problem in red.

const CATEGORIES = [
  {
    id: 1,
    label: "3d",
    name: "3D effects",
    explanation: "Depth or perspective can distort how large each bar, slice or area looks.",
    check: "Compare the printed values with the sizes you see, or look for a flat version of the chart.",
    drawing: `<path class="ink" d="M12 70H110"/><path class="soft" d="M22 70V44H40V70Z"/><path class="flag" d="M22 44L32 34H50L40 44ZM40 44L50 34V60L40 70Z"/><path class="soft" d="M64 70V28H82V70Z"/><path class="flag" d="M64 28L74 18H92L82 28ZM82 28L92 18V60L82 70Z"/>`,
  },
  {
    id: 2,
    label: "discretized continuous variable",
    name: "Discretized continuous variable",
    explanation: "A continuous quantity is cut into categories, so values near a boundary can look more different than they are.",
    check: "See where the category boundaries fall and how close the original values are to them.",
    drawing: `<path class="ink" d="M12 10V70H110"/><path class="ink dash" d="M16 64C48 60 72 32 106 16"/><path class="flag line" d="M16 62H46V42H76V20H106"/>`,
  },
  {
    id: 3,
    label: "dual axis",
    name: "Dual axis",
    explanation: "Two value axes with different scales share one chart. Where the lines cross or diverge may depend only on the chosen scales.",
    check: "Read each series against its own axis, and be careful with apparent correlations.",
    drawing: `<path class="ink" d="M14 10V70H106"/><path class="flag line" d="M106 10V70M102 18H110M102 34H110M102 52H110"/><path class="ink" d="M10 22H18M10 46H18"/><path class="ink" d="M22 58L48 44L72 48L98 24"/><path class="flag line" d="M22 26L48 36L72 30L98 54"/>`,
  },
  {
    id: 4,
    label: "inappropriate axis range",
    name: "Inappropriate axis range",
    explanation: "The axis covers a range so broad or so narrow that it hides or exaggerates the trend.",
    check: "Compare the axis limits with the smallest and largest values in the data.",
    drawing: `<path class="ink" d="M16 8V70H110"/><path class="ink" d="M20 60L42 56L64 59L86 54L106 57"/><path class="flag line" d="M62 12V46M57 12H67M57 46H67"/>`,
  },
  {
    id: 5,
    label: "inappropriate item order",
    name: "Inappropriate item order",
    explanation: "Items appear in an unusual order, such as dates out of sequence, which can suggest a trend that is not there.",
    check: "Read the labels in order, then picture the chart in its natural order.",
    drawing: `<path class="ink" d="M12 58H110"/><path class="soft" d="M20 58V40H40V58ZM50 58V28H70V58ZM80 58V14H100V58Z"/><g class="text flagtext"><text x="30" y="73">Mar</text><text x="60" y="73">Jan</text><text x="90" y="73">Feb</text></g>`,
  },
  {
    id: 6,
    label: "inappropriate use of line chart",
    name: "Inappropriate use of line chart",
    explanation: "A line connects points with no natural sequence, such as separate categories, and implies a continuous change between them.",
    check: "Ask whether the space between two points means anything. If not, bars or dots may be clearer.",
    drawing: `<path class="ink" d="M12 58H110"/><path class="flag line" d="M28 44L60 18L92 36"/><g class="dot"><circle cx="28" cy="44" r="4"/><circle cx="60" cy="18" r="4"/><circle cx="92" cy="36" r="4"/></g><g class="text"><text x="28" y="73">Cats</text><text x="60" y="73">Dogs</text><text x="92" y="73">Fish</text></g>`,
  },
  {
    id: 7,
    label: "inappropriate use of pie chart",
    name: "Inappropriate use of pie chart",
    explanation: "The slices do not represent parts of a single whole, so a pie shape gives the wrong impression.",
    check: "Check that the slices add up to one meaningful total, and to 100% if percentages are shown.",
    drawing: `<circle class="soft" cx="60" cy="40" r="32"/><path class="ink" d="M60 40V8M60 40L87.7 56M60 40L32.3 56"/><g class="text flagtext"><text x="76" y="33">60%</text><text x="44" y="33">70%</text><text x="60" y="64">50%</text></g>`,
  },
  {
    id: 8,
    label: "inconsistent binning size",
    name: "Inconsistent binning size",
    explanation: "Values such as ages or years are grouped into ranges of unequal width, so the groups are hard to compare.",
    check: "Compare the width of each range before comparing their values.",
    drawing: `<path class="ink" d="M8 58H114"/><path class="soft" d="M12 58V40H32V58ZM36 58V32H56V58Z"/><path class="flag" d="M60 58V14H110V58Z"/><g class="text"><text x="22" y="73">0–9</text><text x="49" y="73">10–19</text></g><g class="text flagtext"><text x="90" y="73">20–60</text></g>`,
  },
  {
    id: 9,
    label: "inconsistent tick intervals",
    name: "Inconsistent tick intervals",
    explanation: "Axis ticks are evenly spaced but the values next to them are not, which can distort the shape of the data.",
    check: "Read the tick values in sequence and check whether they follow a consistent step or a labelled scale.",
    drawing: `<path class="ink" d="M34 8V70H110"/><path class="flag line" d="M29 14H39M29 32H39M29 50H39M29 68H39"/><path class="ink" d="M40 62L62 48L82 34L104 18"/><g class="text flagtext end"><text x="25" y="18">100</text><text x="25" y="36">50</text><text x="25" y="54">10</text><text x="25" y="72">0</text></g>`,
  },
  {
    id: 10,
    label: "inverted axis",
    name: "Inverted axis",
    explanation: "An axis runs opposite to the usual direction, so an increase can look like a decrease.",
    check: "Read the axis values to see which direction means more.",
    drawing: `<path class="ink" d="M34 8V70H110"/><path class="flag line" d="M34 14V62M28 55L34 64L40 55"/><path class="ink" d="M44 18L64 30L84 42L104 58"/><g class="text flagtext end"><text x="24" y="18">0</text><text x="24" y="68">100</text></g>`,
  },
  {
    id: 11,
    label: "misrepresentation",
    name: "Misrepresentation",
    explanation: "Printed values do not match the size of the shapes that represent them.",
    check: "Compare the printed values with the relative size of the shapes.",
    drawing: `<path class="ink" d="M12 70H110"/><path class="soft" d="M26 70V24H50V70ZM70 70V50H94V70Z"/><g class="text flagtext"><text x="38" y="18">20</text><text x="82" y="44">40</text></g>`,
  },
  {
    id: 12,
    label: "truncated axis",
    name: "Truncated axis",
    explanation: "The value axis does not start at zero, so differences can look larger than they are.",
    check: "Look at where the axis starts.",
    drawing: `<path class="ink" d="M34 8V70H110"/><path class="soft" d="M46 70V54H66V70ZM78 70V18H98V70Z"/><path class="flag line" d="M29 70H39"/><g class="text end"><text x="25" y="20">95</text></g><g class="text flagtext end"><text x="25" y="74">90</text></g>`,
  },
];

// Finds a category from the text sent by the API.
function findCategory(label) {
  return CATEGORIES.find((category) => category.label === label);
}

// Builds the small drawing for a category.
function createDrawing(category) {
  const box = document.createElement("div");
  box.className = "drawing";
  box.setAttribute("aria-hidden", "true");
  box.innerHTML = `<svg viewBox="0 0 120 80" focusable="false">${category.drawing}</svg>`;
  return box;
}
