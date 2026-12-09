// First step for every upload: is the image clear enough to analyze?
// A low resolution or a blurred image stops here, before the chart check and
// the analysis. The original upload is never changed.
// These conservative, provisional heuristics cannot establish text readability.
const QUALITY_POLICY = Object.freeze({
  minLongSide: 320,
  minShortSide: 160,
  maxSampleSide: 1024,
  minGradientEnergy: 2,
  minEdgeFraction: 0.01,
  maxBlurRatio: 0.12,
});

function assessImageQuality(width, height, rgba, sampleWidth, sampleHeight) {
  const issues = [];
  if (Math.max(width, height) < QUALITY_POLICY.minLongSide ||
      Math.min(width, height) < QUALITY_POLICY.minShortSide) {
    issues.push(
      `The image is ${width} × ${height} pixels, which is too small: ` +
      `it needs at least ${QUALITY_POLICY.minLongSide} pixels on its longer side ` +
      `and ${QUALITY_POLICY.minShortSide} pixels on its shorter side.`
    );
  }
  let blurRatio = null;
  if (rgba && sampleWidth >= 3 && sampleHeight >= 3) {
    const gray = new Float32Array(sampleWidth * sampleHeight);
    // Composite onto white for measurement only; transparent PNGs need this.
    for (let i = 0; i < gray.length; i++) {
      const a = rgba[4 * i + 3] / 255;
      gray[i] = a * (0.2126 * rgba[4 * i] + 0.7152 * rgba[4 * i + 1] +
                    0.0722 * rgba[4 * i + 2]) + (1 - a) * 255;
    }
    let gradient = 0, laplacian = 0, edgePixels = 0, count = 0;
    for (let y = 1; y < sampleHeight - 1; y++) {
      for (let x = 1; x < sampleWidth - 1; x++) {
        const i = y * sampleWidth + x;
        const dx = (gray[i + 1] - gray[i - 1]) / 2;
        const dy = (gray[i + sampleWidth] - gray[i - sampleWidth]) / 2;
        const energy = dx * dx + dy * dy;
        const lap = gray[i - 1] + gray[i + 1] + gray[i - sampleWidth] +
                    gray[i + sampleWidth] - 4 * gray[i];
        gradient += energy;
        laplacian += lap * lap;
        if (energy > 16) edgePixels++;
        count++;
      }
    }
    // Normalize by edge energy: a plain white chart must not be called blurry
    // merely because it contains fewer edges than a photograph.
    if (count && gradient / count >= QUALITY_POLICY.minGradientEnergy &&
        edgePixels / count >= QUALITY_POLICY.minEdgeFraction) {
      blurRatio = laplacian / gradient;
      if (blurRatio < QUALITY_POLICY.maxBlurRatio) {
        issues.push("The image may be blurred. Axis labels, numbers or chart details may be difficult to distinguish.");
      }
    }
  }
  return { width, height, issues, isClear: issues.length === 0, blurRatio };
}

function inspectImageQuality(url) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onerror = reject;
    image.onload = () => {
      const width = image.naturalWidth, height = image.naturalHeight;
      try {
        const scale = Math.min(1, QUALITY_POLICY.maxSampleSide / Math.max(width, height));
        const canvas = document.createElement("canvas");
        canvas.width = Math.max(1, Math.round(width * scale));
        canvas.height = Math.max(1, Math.round(height * scale));
        const context = canvas.getContext("2d", { willReadFrequently: true });
        context.drawImage(image, 0, 0, canvas.width, canvas.height);
        const pixels = context.getImageData(0, 0, canvas.width, canvas.height).data;
        resolve(assessImageQuality(width, height, pixels, canvas.width, canvas.height));
      } catch {
        // The pixels could not be measured: blur is unknown, so it cannot
        // stop the image. The resolution is still checked.
        resolve(assessImageQuality(width, height, null, 0, 0));
      }
    };
    image.src = url;
  });
}
