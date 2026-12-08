// "Save result as image": the chart and its result drawn on one PNG, made in
// the browser (nothing is uploaded), so it can be shared or kept.

const SHARE_COLOURS = {
  flag: "#d6452a", warn: "#d98a12", calm: "#5b6b86", ok: "#1f8a5b",
  ink: "#14213d", muted: "#5b6b86", page: "#f5f7fb", line: "#dfe5ee",
};

function loadImage(url) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = reject;
    image.src = url;
  });
}

// Writes text on several lines within maxWidth; returns the y below it.
function wrapText(context, text, x, y, maxWidth, lineHeight) {
  let line = "";
  for (const word of text.split(" ")) {
    const test = line ? `${line} ${word}` : word;
    if (context.measureText(test).width > maxWidth && line) {
      context.fillText(line, x, y);
      line = word;
      y += lineHeight;
    } else {
      line = test;
    }
  }
  if (line) context.fillText(line, x, y);
  return y + lineHeight;
}

async function saveResultImage(result, chartUrl) {
  const chart = await loadImage(chartUrl);
  const width = 1200, pad = 48, column = 520;
  const scale = Math.min(column / chart.naturalWidth, 520 / chart.naturalHeight);
  const chartWidth = chart.naturalWidth * scale, chartHeight = chart.naturalHeight * scale;
  const height = Math.max(640, chartHeight + 2 * pad + 90);

  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d");
  const font = (size, weight = 400) => `${weight} ${size}px "Segoe UI", system-ui, -apple-system, Roboto, Arial, sans-serif`;

  context.fillStyle = SHARE_COLOURS.page;
  context.fillRect(0, 0, width, height);
  context.fillStyle = SHARE_COLOURS.ink;
  context.font = font(26, 700);
  context.fillText("Chart Check", pad, pad + 18);
  context.fillStyle = SHARE_COLOURS.muted;
  context.font = font(16);
  context.textAlign = "right";
  context.fillText(new Date().toLocaleDateString(), width - pad, pad + 18);
  context.textAlign = "left";

  // The chart, on a white card.
  const top = pad + 50;
  context.fillStyle = "#ffffff";
  context.fillRect(pad, top, column + 24, chartHeight + 24);
  context.drawImage(chart, pad + 12, top + 12, chartWidth, chartHeight);

  // The result.
  const x = pad + column + 64, textWidth = width - x - pad;
  let y = top + 20;
  const tone = SHARE_COLOURS[result.tone] ?? SHARE_COLOURS.ink;
  context.fillStyle = tone;
  context.fillRect(x, y - 16, 8, 64);
  context.fillStyle = SHARE_COLOURS.ink;
  context.font = font(34, 700);
  y = wrapText(context, result.title, x + 24, y + 14, textWidth - 24, 40);
  if (result.score !== null && result.score !== undefined) {
    context.fillStyle = SHARE_COLOURS.muted;
    context.font = font(18);
    context.fillText(`Overall score ${formatModelScore(result.score)} · ${result.word}`, x + 24, y);
    y += 22;
  }

  // The score as a bar with the threshold.
  if (result.score !== null && result.score !== undefined) {
    y += 14;
    context.fillStyle = SHARE_COLOURS.line;
    context.fillRect(x, y, textWidth, 14);
    context.fillStyle = tone;
    context.fillRect(x, y, textWidth * result.score, 14);
    context.fillStyle = SHARE_COLOURS.ink;
    context.fillRect(x + textWidth / 2 - 1, y - 6, 2, 26);
    y += 48;
  }

  context.fillStyle = SHARE_COLOURS.ink;
  context.font = font(20, 700);
  if (result.warnings.length) {
    context.fillText("What the model spotted", x, y);
    y += 32;
    for (const warning of result.warnings.slice(0, 4)) {
      context.font = font(20, 600);
      context.fillStyle = SHARE_COLOURS.ink;
      context.fillText(warning.category.name, x, y);
      context.font = font(16);
      context.fillStyle = SHARE_COLOURS.muted;
      context.fillText(`${strengthFor(warning.score).word} signal · ${formatModelScore(warning.score)}`, x, y + 22);
      y += 56;
    }
  } else {
    context.font = font(18);
    context.fillStyle = SHARE_COLOURS.muted;
    y = wrapText(context, result.summary, x, y, textWidth, 26);
  }

  context.font = font(15);
  context.fillStyle = SHARE_COLOURS.muted;
  wrapText(context, `Model: ${result.model}. Scores are estimates of design issues, not proof: they do not check the data.`,
    x, height - pad - 30, textWidth, 20);

  const link = document.createElement("a");
  link.download = "chart-check-result.png";
  link.href = canvas.toDataURL("image/png");
  link.click();
}
