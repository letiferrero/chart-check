// The example charts of the "Try one of ours" strip (frontend/public/examples/).
// Drawn with invented data by scripts/make_site_examples.py, so the site
// publishes no chart from the datasets. "drawnWith" is the issue each one was
// drawn with: the models may or may not find it, and the page says so.
const EXAMPLES = [
  { file: "truncated-axis.png", title: "Election poll", drawnWith: "truncated axis" },
  { file: "3d-bars.png", title: "Market share in 3D", drawnWith: "3d" },
  { file: "dual-axis.png", title: "Revenue and users", drawnWith: "dual axis" },
  { file: "pie-over-100.png", title: "Contact channels", drawnWith: "inappropriate use of pie chart" },
  { file: "clean-bars.png", title: "Fruit sold", drawnWith: null },
  { file: "clean-line.png", title: "Monthly temperature", drawnWith: null },
];
