"use strict";

(() => {
  const SEEDS = [42, 43, 44, 45, 46];
  const REGIMES = 3;
  const IMAGE_SIZE = 128;
  const MAX_BYTES = 12_000_000;
  const MAX_PIXELS = 25_000_000;
  const IMAGE_TYPES = new Set(["image/jpeg", "image/png", "image/webp"]);
  const WEIGHTS_URL = "data/weights.bin";
  const MODEL_FLOATS = 432 + 16 + 4608 + 32 + 512 + 1;
  const EXPECTED_BYTES = SEEDS.length * REGIMES * MODEL_FLOATS * 4;

  let weightsPromise = null;

  function abortError() {
    return new DOMException("Operação cancelada.", "AbortError");
  }

  function checkAborted(signal) {
    if (signal?.aborted) throw abortError();
  }

  function buildFilter(inSize, outSize) {
    const scale = inSize / outSize;
    const filterScale = Math.max(1, scale);
    const support = filterScale;
    const invFilterScale = 1 / filterScale;
    const maxK = Math.ceil(support * 2) + 2;
    const bounds = new Int32Array(outSize * 2);
    const coeffs = new Int32Array(outSize * maxK);
    const mult = 1 << 22;

    for (let xx = 0; xx < outSize; xx++) {
      const center = (xx + 0.5) * scale;
      const xmin = Math.max(0, Math.floor(center - support + 0.5));
      const xmax = Math.min(inSize, Math.floor(center + support + 0.5));
      const count = xmax - xmin;
      bounds[xx * 2] = xmin;
      bounds[xx * 2 + 1] = count;

      const weights = new Float64Array(count);
      let total = 0;
      for (let i = 0; i < count; i++) {
        const dist = Math.abs((xmin + i + 0.5 - center) * invFilterScale);
        const w = dist < 1 ? 1 - dist : 0;
        weights[i] = w;
        total += w;
      }
      const base = xx * maxK;
      for (let i = 0; i < count; i++) {
        const value = total > 0 ? weights[i] / total : 0;
        coeffs[base + i] = Math.trunc(value * mult + (value < 0 ? -0.5 : 0.5));
      }
    }

    return {bounds, coeffs, stride: maxK};
  }

  function clampByte(value) {
    return value < 0 ? 0 : value > 255 ? 255 : value;
  }

  function resizeBilinear(rgba, width, height, targetSize = IMAGE_SIZE) {
    const horiz = buildFilter(width, targetSize);
    const temp = new Uint8Array(height * targetSize * 3);
    const init = 1 << 21;

    for (let y = 0; y < height; y++) {
      const rowOffset = y * width * 4;
      const outRow = y * targetSize * 3;
      for (let x = 0; x < targetSize; x++) {
        const xmin = horiz.bounds[x * 2];
        const count = horiz.bounds[x * 2 + 1];
        const kBase = x * horiz.stride;
        let r = init, g = init, b = init;
        for (let i = 0; i < count; i++) {
          const w = horiz.coeffs[kBase + i];
          const p = rowOffset + (xmin + i) * 4;
          r += rgba[p] * w;
          g += rgba[p + 1] * w;
          b += rgba[p + 2] * w;
        }
        const out = outRow + x * 3;
        temp[out] = clampByte(r >> 22);
        temp[out + 1] = clampByte(g >> 22);
        temp[out + 2] = clampByte(b >> 22);
      }
    }

    const vert = buildFilter(height, targetSize);
    const plane = targetSize * targetSize;
    const tensor = new Float32Array(3 * plane);
    const inv255 = 1 / 255;

    for (let y = 0; y < targetSize; y++) {
      const ymin = vert.bounds[y * 2];
      const count = vert.bounds[y * 2 + 1];
      const kBase = y * vert.stride;
      const rowIndex = y * targetSize;
      for (let x = 0; x < targetSize; x++) {
        let r = init, g = init, b = init;
        for (let i = 0; i < count; i++) {
          const w = vert.coeffs[kBase + i];
          const p = ((ymin + i) * targetSize + x) * 3;
          r += temp[p] * w;
          g += temp[p + 1] * w;
          b += temp[p + 2] * w;
        }
        const idx = rowIndex + x;
        tensor[idx] = clampByte(r >> 22) * inv255;
        tensor[plane + idx] = clampByte(g >> 22) * inv255;
        tensor[2 * plane + idx] = clampByte(b >> 22) * inv255;
      }
    }

    return tensor;
  }

  function conv3x3Relu(input, inC, height, width, weights, wOffset, bOffset) {
    const outC = inC === 3 ? 16 : 32;
    const plane = height * width;
    const output = new Float32Array(outC * plane);

    for (let oc = 0; oc < outC; oc++) {
      const bias = weights[bOffset + oc];
      const outBase = oc * plane;
      output.fill(bias, outBase, outBase + plane);

      for (let ic = 0; ic < inC; ic++) {
        const inBase = ic * plane;
        const kBase = wOffset + (oc * inC + ic) * 9;
        const k00 = weights[kBase], k01 = weights[kBase + 1], k02 = weights[kBase + 2];
        const k10 = weights[kBase + 3], k11 = weights[kBase + 4], k12 = weights[kBase + 5];
        const k20 = weights[kBase + 6], k21 = weights[kBase + 7], k22 = weights[kBase + 8];

        for (let y = 0; y < height; y++) {
          const rowOut = outBase + y * width;
          const rowMid = inBase + y * width;
          const hasTop = y > 0;
          const hasBot = y + 1 < height;
          const rowTop = rowMid - width;
          const rowBot = rowMid + width;

          for (let x = 0; x < width; x++) {
            const hasLeft = x > 0;
            const hasRight = x + 1 < width;
            let acc = input[rowMid + x] * k11;
            if (hasLeft) acc += input[rowMid + x - 1] * k10;
            if (hasRight) acc += input[rowMid + x + 1] * k12;
            if (hasTop) {
              if (hasLeft) acc += input[rowTop + x - 1] * k00;
              acc += input[rowTop + x] * k01;
              if (hasRight) acc += input[rowTop + x + 1] * k02;
            }
            if (hasBot) {
              if (hasLeft) acc += input[rowBot + x - 1] * k20;
              acc += input[rowBot + x] * k21;
              if (hasRight) acc += input[rowBot + x + 1] * k22;
            }
            output[rowOut + x] += acc;
          }
        }
      }

      for (let i = outBase, end = outBase + plane; i < end; i++) {
        if (output[i] < 0) output[i] = 0;
      }
    }

    return output;
  }

  function maxPool2x2(input, channels, height, width) {
    const outH = height >> 1;
    const outW = width >> 1;
    const inPlane = height * width;
    const outPlane = outH * outW;
    const output = new Float32Array(channels * outPlane);

    for (let c = 0; c < channels; c++) {
      const inBase = c * inPlane;
      const outBase = c * outPlane;
      for (let y = 0; y < outH; y++) {
        const r0 = inBase + (y * 2) * width;
        const r1 = r0 + width;
        const outRow = outBase + y * outW;
        for (let x = 0; x < outW; x++) {
          const sx = x * 2;
          const m0 = input[r0 + sx] > input[r0 + sx + 1] ? input[r0 + sx] : input[r0 + sx + 1];
          const m1 = input[r1 + sx] > input[r1 + sx + 1] ? input[r1 + sx] : input[r1 + sx + 1];
          output[outRow + x] = m0 > m1 ? m0 : m1;
        }
      }
    }

    return output;
  }

  function smoothMap3x3(src, size) {
    const tmp = new Float32Array(size * size);
    const dst = new Float32Array(size * size);
    for (let y = 0; y < size; y++) {
      const row = y * size;
      for (let x = 0; x < size; x++) {
        const l = x > 0 ? src[row + x - 1] : src[row + x];
        const c = src[row + x];
        const r = x + 1 < size ? src[row + x + 1] : src[row + x];
        tmp[row + x] = (l + c * 2 + r) * 0.25;
      }
    }
    for (let y = 0; y < size; y++) {
      const top = (y > 0 ? y - 1 : y) * size;
      const mid = y * size;
      const bot = (y + 1 < size ? y + 1 : y) * size;
      for (let x = 0; x < size; x++) {
        dst[mid + x] = (tmp[top + x] + tmp[mid + x] * 2 + tmp[bot + x]) * 0.25;
      }
    }
    return dst;
  }

  function computeAttentionMap(h2, weights, fcw, logit) {
    const size = 64;
    const plane = size * size;
    const raw = new Float32Array(plane);
    const sign = logit >= 0 ? 1 : -1;

    for (let y = 0; y < size; y++) {
      const fy = Math.max(0, Math.min(3, (y + 0.5) / 16 - 0.5));
      const y0 = Math.floor(fy);
      const y1 = Math.min(3, y0 + 1);
      const wy = fy - y0;
      const wy0 = 1 - wy;

      for (let x = 0; x < size; x++) {
        const fx = Math.max(0, Math.min(3, (x + 0.5) / 16 - 0.5));
        const x0 = Math.floor(fx);
        const x1 = Math.min(3, x0 + 1);
        const wx = fx - x0;
        const w00 = wy0 * (1 - wx);
        const w01 = wy0 * wx;
        const w10 = wy * (1 - wx);
        const w11 = wy * wx;
        const i00 = y0 * 4 + x0;
        const i01 = y0 * 4 + x1;
        const i10 = y1 * 4 + x0;
        const i11 = y1 * 4 + x1;
        const pos = y * size + x;

        let sum = 0;
        for (let c = 0; c < 32; c++) {
          const act = h2[c * plane + pos];
          if (act === 0) continue;
          const wb = fcw + c * 16;
          const w = weights[wb + i00] * w00 + weights[wb + i01] * w01
            + weights[wb + i10] * w10 + weights[wb + i11] * w11;
          sum += act * w;
        }
        const signed = sum * sign;
        raw[pos] = signed > 0 ? signed : 0;
      }
    }

    const blurred = smoothMap3x3(raw, size);
    const sorted = Float32Array.from(blurred).sort();
    const scale = sorted[Math.floor((plane - 1) * 0.995)] || sorted[plane - 1];
    const map = new Uint8Array(plane);
    if (scale > 1e-7) {
      const inv = 255 / scale;
      for (let i = 0; i < plane; i++) {
        const v = Math.round(blurred[i] * inv);
        map[i] = v > 255 ? 255 : v;
      }
    }
    return map;
  }

  function runSpiralCNNWithMap(tensor, weights, modelOffset) {
    const c1w = modelOffset;
    const c1b = c1w + 432;
    const c2w = c1b + 16;
    const c2b = c2w + 4608;
    const fcw = c2b + 32;
    const fcb = fcw + 512;

    const h1 = conv3x3Relu(tensor, 3, IMAGE_SIZE, IMAGE_SIZE, weights, c1w, c1b);
    const p1 = maxPool2x2(h1, 16, IMAGE_SIZE, IMAGE_SIZE);
    const h2 = conv3x3Relu(p1, 16, 64, 64, weights, c2w, c2b);

    let logit = weights[fcb];
    let fcIndex = 0;
    const inv256 = 1 / 256;

    for (let c = 0; c < 32; c++) {
      const base = c * 64 * 64;
      for (let by = 0; by < 4; by++) {
        const y0 = by * 16;
        for (let bx = 0; bx < 4; bx++) {
          const x0 = bx * 16;
          let sum = 0;
          for (let dy = 0; dy < 16; dy++) {
            const row = base + (y0 + dy) * 64 + x0;
            for (let dx = 0; dx < 16; dx++) sum += h2[row + dx];
          }
          logit += sum * inv256 * weights[fcw + fcIndex++];
        }
      }
    }

    return {logit, map: computeAttentionMap(h2, weights, fcw, logit)};
  }

  function runSpiralCNN(tensor, weights, modelOffset) {
    return runSpiralCNNWithMap(tensor, weights, modelOffset).logit;
  }

  async function loadWeights() {
    if (!weightsPromise) {
      weightsPromise = fetch(WEIGHTS_URL)
        .then(response => {
          if (!response.ok) throw new Error("Não foi possível carregar os pesos dos modelos.");
          return response.arrayBuffer();
        })
        .then(buffer => {
          if (buffer.byteLength !== EXPECTED_BYTES) {
            throw new Error("Arquivo de pesos incompatível.");
          }
          return new Float32Array(buffer);
        })
        .catch(error => {
          weightsPromise = null;
          throw error;
        });
    }
    return weightsPromise;
  }

  async function decodeImage(blob) {
    if (blob.size <= 0 || blob.size > MAX_BYTES) {
      throw new Error("Escolha uma imagem de até 12 MB.");
    }
    if (blob.type && !IMAGE_TYPES.has(blob.type)) {
      throw new Error("Envie um JPG, PNG ou WebP.");
    }

    let source;
    let width;
    let height;
    let cleanup;

    if (typeof createImageBitmap === "function") {
      try {
        source = await createImageBitmap(blob);
      } catch (error) {
        throw new Error("O arquivo de imagem é inválido.", {cause: error});
      }
      width = source.width;
      height = source.height;
      cleanup = () => source.close();
    } else {
      const url = URL.createObjectURL(blob);
      const image = new Image();
      image.src = url;
      try {
        await image.decode();
      } catch (error) {
        URL.revokeObjectURL(url);
        throw new Error("O arquivo de imagem é inválido.", {cause: error});
      }
      source = image;
      width = image.naturalWidth;
      height = image.naturalHeight;
      cleanup = () => URL.revokeObjectURL(url);
    }

    try {
      if (width * height > MAX_PIXELS) {
        throw new Error("A imagem tem mais de 25 megapixels.");
      }
      const canvas = typeof OffscreenCanvas === "function"
        ? new OffscreenCanvas(width, height)
        : Object.assign(document.createElement("canvas"), {width, height});
      const ctx = canvas.getContext("2d", {willReadFrequently: true});
      ctx.fillStyle = "#000";
      ctx.fillRect(0, 0, width, height);
      ctx.drawImage(source, 0, 0);
      return ctx.getImageData(0, 0, width, height);
    } finally {
      cleanup();
    }
  }

  async function predictDetailed(blob, seed, signal) {
    checkAborted(signal);
    const seedIndex = SEEDS.indexOf(Number(seed));
    if (seedIndex < 0) throw new Error("Selecione uma semente entre 42 e 46.");

    const [weights, imageData] = await Promise.all([loadWeights(), decodeImage(blob)]);
    checkAborted(signal);

    await new Promise(resolve => setTimeout(resolve, 0));
    checkAborted(signal);

    const tensor = resizeBilinear(imageData.data, imageData.width, imageData.height);
    const logits = [];
    const maps = [];
    for (let regime = 0; regime < REGIMES; regime++) {
      checkAborted(signal);
      const offset = (seedIndex * REGIMES + regime) * MODEL_FLOATS;
      const result = runSpiralCNNWithMap(tensor, weights, offset);
      logits.push(result.logit);
      maps.push(result.map);
    }
    return {logits, maps, mapSize: 64};
  }

  async function predict(blob, seed, signal) {
    return (await predictDetailed(blob, seed, signal)).logits;
  }

  const api = {predict, predictDetailed, resizeBilinear, runSpiralCNN, runSpiralCNNWithMap, MODEL_FLOATS};
  if (typeof window !== "undefined") window.galaxyInference = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})();
