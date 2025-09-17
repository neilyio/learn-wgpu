/*
   Port of the provided Rust waveform renderer to JavaScript + WebGL2.

   ✔ Data model & LOD builders (SampleBlock, LUT pyramid, SoundChannel, Sound)
   ✔ Paged caches for PCM/LUTs with LRU (browser Cache API + Blob paging)
   ✔ Streaming cache builder (SWC1 binary format) — no "OS files"; persists via Cache API
   ✔ WebGL2 instanced pipelines: columns, AA circles (sample dots), AA polylines (Catmull–Rom)
   ✔ Interaction & physics: phase-locked zoom, pixel-locked sampling, split/mono lanes
   ✔ Performance: typed arrays, preallocated buffers, batched uploads, instancing, LRU pages
   ✔ CORS-safe loading: file picker / drag & drop / synthetic tone (no cross-origin fetches)

   Notes:
   - We mirror the Rust structure closely; where Rust is sync (mmap), browser paging is async.
     Per frame we prefetch required pages, then compute & render. Prefetch is aggressively
     pipelined and cached; frames wait only when data isn't yet resident.
   - SWC1 layout matches the Rust builder, enabling identical LOD traversal math.
*/

/* --------------------------- Constants & Utilities --------------------------- */

const WAVE_PRIMARY = [52 / 255, 152 / 255, 219 / 255, 1];
const lightenRGBA = (base, amt) => {
  const t = Math.min(Math.max(amt, 0), 1);
  const w = [1, 1, 1, base[3]];
  return [
    base[0] + (w[0] - base[0]) * t,
    base[1] + (w[1] - base[1]) * t,
    base[2] + (w[2] - base[2]) * t,
    base[3],
  ];
};

const SAMPLE_MAX_V = 0x7fff | 0; // i16::MAX
const LOD_BASE = 64;
const LOD_FACTOR = 4;
const LOD_MAX_LEVELS = 8;

const PCM_PAGE_SAMPLES = 64 * 1024;
const PCM_CACHE_PAGES = 48;

const LUT_PAGE_ITEMS = 4096;
const LUT_CACHE_PAGES = 32;

const clamp = (v, a, b) => Math.min(Math.max(v, a), b);
const lerp = (a, b, t) => a + (b - a) * t;
const smoothstep = (a, b, x) => {
  const t = clamp((x - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
};

/* ---------------------------- API Configuration ---------------------------- */
const SUNO_BASE_URL = "http://localhost:8000";
const SUNO_API_KEY = "3caf01b89d47488c9f6b255ba375ca61";

async function fetchProjectData() {
  try {
    const response = await fetch(
      `${SUNO_BASE_URL}/api/studio/project/06502984-1f79-40d4-9646-f6599cc1610e`,
      {
        method: "GET",
        headers: {
          Accept: "*/*",
          Authorization: `Bearer ${SUNO_API_KEY}`,
          "Device-Id": "16a13878-2eb8-4ee5-a577-15fabceec206",
        },
      },
    );

    const data = await response.json();
    console.log("Project data:", data);
    // Build a timeline from the fetched project and hook it up
    if (data && data.state && data.state.tracks) {
      app.setTimelineFromProject(data);
      if (!app.widget.sound) {
        // ensure something is audible/visible
        app.widget.openSynthetic();
        updateHelp();
      }
      app.requestFrame();
    }
  } catch (error) {
    console.error("Error fetching project data:", error);
  }
}

// Call on page load
window.addEventListener("load", fetchProjectData);

/* ------------------------------ Random Helpers ------------------------------ */

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function sha256Hex(buf) {
  const hash = await crypto.subtle.digest("SHA-256", buf);
  const a = new Uint8Array(hash);
  return [...a].map((x) => x.toString(16).padStart(2, "0")).join("");
}

function hexToRGBA(hex, a = 1) {
  if (!hex) return [1, 1, 1, a];
  const s = hex.replace("#", "");
  const r = parseInt(s.slice(0, 2), 16) / 255;
  const g = parseInt(s.slice(2, 4), 16) / 255;
  const b = parseInt(s.slice(4, 6), 16) / 255;
  return [r, g, b, a];
}

/* ---------------------------- Browser Cache API ----------------------------- */
/* We store SWC1 blobs in Cache Storage under key: /swcache/<hash>. */
const SWC_CACHE_NAME = "swc1-cache-v1";
async function swc_cachePut(hash, blob) {
  const c = await caches.open(SWC_CACHE_NAME);
  const url = new URL(`/swcache/${hash}`, location.origin).toString();
  await c.put(
    new Request(url, { method: "GET" }),
    new Response(blob, {
      headers: { "Content-Type": "application/octet-stream", "X-SWC1": "1" },
    }),
  );
  return url;
}
async function swc_cacheMatch(hash) {
  const c = await caches.open(SWC_CACHE_NAME);
  const url = new URL(`/swcache/${hash}`, location.origin).toString();
  const res = await c.match(url);
  if (!res) return null;
  return { url, blob: await res.blob() };
}

/* ------------------------------ Paged Providers ----------------------------- */

class BlobPageProvider {
  constructor(blob, byteOffset, samplesCount) {
    this.blob = blob;
    this.byteOffset = byteOffset | 0;
    this.len = samplesCount | 0; // number of i16 samples
  }
  async readPage(pageIndex, pageSamples) {
    const startSample = pageIndex * pageSamples;
    if (startSample >= this.len) return new Int16Array(0);
    const endSample = Math.min(startSample + pageSamples, this.len);
    const byteStart = this.byteOffset + startSample * 2;
    const byteEnd = this.byteOffset + endSample * 2;
    const ab = await this.blob.slice(byteStart, byteEnd).arrayBuffer();
    return new Int16Array(ab);
  }
}

/* Small LRU for numeric keys -> Int16Array pages */
class PagedCacheState {
  constructor(capacity) {
    this.capacity = Math.max(1, capacity | 0);
    this.pages = new Map(); // key -> {data:Int16Array}
    this.order = []; // LRU queue of keys (oldest at 0)
    this.lastPage = -1;
  }
  get(k) {
    return this.pages.get(k)?.data || null;
  }
  has(k) {
    return this.pages.has(k);
  }
  touch(k) {
    const i = this.order.indexOf(k);
    if (i !== -1) this.order.splice(i, 1);
    this.order.push(k);
  }
  insert(k, data) {
    if (this.pages.has(k)) {
      this.pages.set(k, { data });
      this.touch(k);
      return;
    }
    if (this.order.length >= this.capacity) {
      const evict = this.order.shift();
      if (evict !== undefined) this.pages.delete(evict);
    }
    this.pages.set(k, { data });
    this.order.push(k);
  }
}

class PagedI16 {
  constructor(provider, lenSamples, pageSamples, capacityPages) {
    this.provider = provider; // BlobPageProvider
    this.len = lenSamples | 0;
    this.pageSamples = pageSamples | 0;
    this.state = new PagedCacheState(capacityPages | 0);
  }
  pageOf(i) {
    return Math.floor(i / this.pageSamples) | 0;
  }
  async ensurePage(p) {
    if (this.state.lastPage === p) return;
    if (this.state.has(p)) {
      this.state.lastPage = p;
      return;
    }
    const data = await this.provider.readPage(p, this.pageSamples);
    this.state.insert(p, data);
    this.state.lastPage = p;
  }
  async get(i) {
    if (i < 0 || i >= this.len) return 0;
    const p = this.pageOf(i);
    await this.ensurePage(p);
    const dat = this.state.get(p);
    const base = p * this.pageSamples;
    const j = i - base;
    return dat && j >= 0 && j < dat.length ? dat[j] : 0;
  }
  getSync(i) {
    if (i < 0 || i >= this.len) return 0;
    const p = this.pageOf(i);
    const dat = this.state.get(p);
    if (!dat) return 0;
    const base = p * this.pageSamples;
    const j = i - base;
    return j >= 0 && j < dat.length ? dat[j] : 0;
  }
  async prefetchRange(start, count) {
    if (count <= 0) return;
    const end = Math.min(start + count, this.len);
    if (end <= start) return;
    const p0 = this.pageOf(start);
    const p1 = this.pageOf(end - 1);
    // Fire-and-forget parallel page loads
    await Promise.all(
      Array.from({ length: p1 - p0 + 1 }, (_, k) => this.ensurePage(p0 + k)),
    );
  }
}

/* SliceI16: Owned (Int16Array) or Paged view */
class SliceI16 {
  static Owned(typed) {
    return { kind: "Owned", data: typed };
  }
  static Paged(inner) {
    return { kind: "Paged", inner };
  }
  static len(slice) {
    return slice.kind === "Owned" ? slice.data.length : slice.inner.len;
  }
  static async get(slice, i) {
    if (slice.kind === "Owned")
      return i >= 0 && i < slice.data.length ? slice.data[i] : 0;
    return await slice.inner.get(i);
  }
  static getSync(slice, i) {
    if (slice.kind === "Owned")
      return i >= 0 && i < slice.data.length ? slice.data[i] : 0;
    return slice.inner.getSync(i);
  }
  static async prefetchRange(slice, start, count) {
    if (slice.kind === "Paged") await slice.inner.prefetchRange(start, count);
  }
  static asTyped(slice) {
    if (slice.kind === "Owned") return slice.data;
    throw new Error("Paged slice is not contiguous");
  }
  static set(slice, i, v) {
    if (slice.kind === "Owned") slice.data[i] = v;
    else throw new Error("Cannot mutate paged slice");
  }
}

/* ----------------------------- Sample Block/LUT ----------------------------- */

class LutLevelSlice {
  constructor(stride, minsSlice, maxsSlice) {
    this.stride = stride | 0;
    this.mins = minsSlice; // SliceI16
    this.maxs = maxsSlice; // SliceI16
  }
}
class SampleBlock {
  static MAX_SAMPLES = 131072;
  constructor() {
    this.samples = SliceI16.Owned(new Int16Array(SampleBlock.MAX_SAMPLES));
    this.len = 0;
    this.luts = [];
  }
  setSample(i, v) {
    SliceI16.set(this.samples, i, v | 0);
  }
  recalcLuts() {
    this.luts.length = 0;
    if (!this.len) return;

    // Level 0 from PCM in LOD_BASE chunks
    const base = LOD_BASE | 0;
    const items0 = Math.floor((this.len + base - 1) / base);
    const mins0 = new Int16Array(items0);
    const maxs0 = new Int16Array(items0);
    mins0.fill(0x7fff);
    maxs0.fill(-0x8000);
    const s = SliceI16.asTyped(this.samples);
    let idx = 0,
      out = 0,
      mn = 0x7fff,
      mx = -0x8000,
      cnt = 0;
    for (let i = 0; i < this.len; i++) {
      const v = s[i];
      if (v < mn) mn = v;
      if (v > mx) mx = v;
      cnt++;
      if (cnt === base) {
        mins0[out] = mn;
        maxs0[out] = mx;
        out++;
        mn = 0x7fff;
        mx = -0x8000;
        cnt = 0;
      }
    }
    if (cnt > 0) {
      mins0[out] = mn;
      maxs0[out] = mx;
    }
    this.luts.push(
      new LutLevelSlice(base, SliceI16.Owned(mins0), SliceI16.Owned(maxs0)),
    );

    // Coarser levels 4:1
    while (this.luts.length < LOD_MAX_LEVELS) {
      const prev = this.luts[this.luts.length - 1];
      const nextStride = prev.stride * LOD_FACTOR;
      if (nextStride > SampleBlock.MAX_SAMPLES) break;
      const pmins = SliceI16.asTyped(prev.mins);
      const pmaxs = SliceI16.asTyped(prev.maxs);
      const prevItems = pmins.length | 0;
      if (!prevItems) break;
      const items = Math.floor((prevItems + LOD_FACTOR - 1) / LOD_FACTOR);
      if (items === 1) {
        let mn = 0x7fff,
          mx = -0x8000;
        for (let j = 0; j < prevItems; j++) {
          const a = pmins[j];
          const b = pmaxs[j];
          if (a < mn) mn = a;
          if (b > mx) mx = b;
        }
        this.luts.push(
          new LutLevelSlice(
            nextStride,
            SliceI16.Owned(Int16Array.of(mn)),
            SliceI16.Owned(Int16Array.of(mx)),
          ),
        );
        break;
      }
      const mins = new Int16Array(items);
      mins.fill(0x7fff);
      const maxs = new Int16Array(items);
      maxs.fill(-0x8000);
      for (let i = 0; i < items; i++) {
        const basei = i * LOD_FACTOR,
          end = Math.min(basei + LOD_FACTOR, prevItems);
        let mn = 0x7fff,
          mx = -0x8000;
        for (let j = basei; j < end; j++) {
          const a = pmins[j];
          if (a < mn) mn = a;
          const b = pmaxs[j];
          if (b > mx) mx = b;
        }
        mins[i] = mn;
        maxs[i] = mx;
      }
      this.luts.push(
        new LutLevelSlice(
          nextStride,
          SliceI16.Owned(mins),
          SliceI16.Owned(maxs),
        ),
      );
    }
  }
}

/* ---------------------------- Channel / Scanning ---------------------------- */

class SoundPos {
  constructor(blockIdx = 0, sampleIdx = 0) {
    this.block_idx = blockIdx | 0;
    this.sample_idx = sampleIdx | 0;
  }
}
class AbsScan {
  constructor(pos, abs) {
    this.pos = pos;
    this.abs = abs | 0;
  }
}

class SoundChannel {
  constructor() {
    this.blocks = [];
    this.total_len = 0;
  }
  getSoundPosFromSampleIdx(sampleIdx) {
    let si = Math.max(0, sampleIdx | 0);
    let block_idx = 0;
    while (block_idx < this.blocks.length) {
      const len = this.blocks[block_idx].len | 0;
      if (si < len) break;
      si -= len;
      block_idx++;
    }
    return new SoundPos(block_idx, Math.max(0, si | 0));
  }
  incrementSoundPos(pos, numSamples) {
    if (pos.block_idx >= this.blocks.length) return null;
    let block = this.blocks[pos.block_idx];
    let n = numSamples | 0;
    while (n > 0) {
      if (pos.sample_idx + n < block.len) {
        pos.sample_idx += n;
        n = 0;
      } else {
        const step = block.len - pos.sample_idx;
        n -= step;
        pos.block_idx++;
        if (pos.block_idx >= this.blocks.length) return null;
        block = this.blocks[pos.block_idx];
        pos.sample_idx = 0;
      }
    }
    return block;
  }
  getLength() {
    return this.total_len | 0;
  }
  scanInit(startAbs) {
    return new AbsScan(
      this.getSoundPosFromSampleIdx(startAbs | 0),
      startAbs | 0,
    );
  }
  scanAdvanceTo(scan, targetAbs) {
    const t = targetAbs | 0;
    if (t > scan.abs) {
      const step = t - scan.abs;
      this.incrementSoundPos(scan.pos, step);
      scan.abs = t;
    }
  }
  async scanSampleAt(scan) {
    if (scan.pos.block_idx >= this.blocks.length) return 0;
    const b = this.blocks[scan.pos.block_idx];
    if (scan.pos.sample_idx < b.len)
      return await SliceI16.get(b.samples, scan.pos.sample_idx);
    return 0;
  }
  async scanPeekNext(scan) {
    if (scan.pos.block_idx >= this.blocks.length) return 0;
    const b = this.blocks[scan.pos.block_idx];
    if (scan.pos.sample_idx + 1 < b.len)
      return await SliceI16.get(b.samples, scan.pos.sample_idx + 1);
    // cross-block
    const tmp = new AbsScan(
      new SoundPos(scan.pos.block_idx, scan.pos.sample_idx),
      scan.abs,
    );
    if (this.incrementSoundPos(tmp.pos, 1)) return await this.scanSampleAt(tmp);
    return await this.scanSampleAt(scan);
  }
  pickLevelFor(samplesThisPx, block) {
    let best = 0;
    for (let i = 0; i < block.luts.length; i++) {
      if (block.luts[i].stride <= samplesThisPx) best = i;
      else break;
    }
    return best | 0;
  }

  /* === Prefetch helpers (once per visible window) === */
  async _prefetch_pcm_range(startAbs, count) {
    let pos = this.getSoundPosFromSampleIdx(startAbs | 0);
    let remaining = count | 0;
    while (remaining > 0 && pos.block_idx < this.blocks.length) {
      const blk = this.blocks[pos.block_idx];
      const avail = Math.max(0, blk.len - pos.sample_idx);
      const take = Math.min(remaining, avail);
      if (take > 0)
        await SliceI16.prefetchRange(blk.samples, pos.sample_idx, take);
      remaining -= take;
      if (!this.incrementSoundPos(pos, take)) break;
    }
  }
  async _prefetch_lut_range(level, startAbs, count) {
    let pos = this.getSoundPosFromSampleIdx(startAbs | 0);
    let remaining = count | 0;
    while (remaining > 0 && pos.block_idx < this.blocks.length) {
      const blk = this.blocks[pos.block_idx];
      const useLvl = Math.min(level, blk.luts.length - 1);
      const stride = blk.luts[useLvl].stride | 0;
      const avail = Math.max(0, blk.len - pos.sample_idx);
      const take = Math.min(remaining, avail);
      if (take > 0) {
        const itemStart = Math.floor(pos.sample_idx / stride);
        const last = pos.sample_idx + take - 1;
        const itemEnd = Math.floor(last / stride);
        const items = Math.max(0, itemEnd - itemStart + 1);
        if (items > 0) {
          await SliceI16.prefetchRange(blk.luts[useLvl].mins, itemStart, items);
          await SliceI16.prefetchRange(blk.luts[useLvl].maxs, itemStart, items);
        }
      }
      remaining -= take;
      if (!this.incrementSoundPos(pos, take)) break;
    }
  }
  async prefetch_for_display(
    start_sample_idx_f,
    width_in_pixels,
    samples_per_pixel,
  ) {
    const start = Math.floor(start_sample_idx_f) | 0;
    if (samples_per_pixel < 1.0) {
      const need = Math.max(
        0,
        Math.ceil(width_in_pixels * samples_per_pixel) + 4,
      );
      await this._prefetch_pcm_range(start, need);
      return;
    }
    let tmp = this.getSoundPosFromSampleIdx(start);
    const blk =
      tmp.block_idx < this.blocks.length ? this.blocks[tmp.block_idx] : null;
    const lvl = blk
      ? this.pickLevelFor(Math.max(1, Math.floor(samples_per_pixel)), blk)
      : 0;
    const stride = blk ? blk.luts[lvl].stride | 0 : 64;
    const need =
      Math.ceil(width_in_pixels * Math.ceil(samples_per_pixel)) + stride * 2;
    if (lvl === 0) {
      await this._prefetch_pcm_range(start, need + LOD_BASE * 2);
    } else {
      await this._prefetch_lut_range(lvl, start, need);
      await this._prefetch_lut_range(lvl - 1, start, need + stride);
    }
  }

  /* === Sync scan helpers (assumes prefetch done) === */
  scanSampleAtSync(scan) {
    if (scan.pos.block_idx >= this.blocks.length) return 0;
    const b = this.blocks[scan.pos.block_idx];
    if (scan.pos.sample_idx < b.len)
      return SliceI16.getSync(b.samples, scan.pos.sample_idx) | 0;
    return 0;
  }
  scanPeekNextSync(scan) {
    if (scan.pos.block_idx >= this.blocks.length) return 0;
    const b = this.blocks[scan.pos.block_idx];
    if (scan.pos.sample_idx + 1 < b.len)
      return SliceI16.getSync(b.samples, scan.pos.sample_idx + 1) | 0;
    const tmp = new AbsScan(
      new SoundPos(scan.pos.block_idx, scan.pos.sample_idx),
      scan.abs,
    );
    if (this.incrementSoundPos(tmp.pos, 1)) return this.scanSampleAtSync(tmp);
    return this.scanSampleAtSync(scan);
  }

  /* === Sync LOD gather (uses getSync after prefetch) === */
  calc_min_max_for_range_lod_sync(pos, numSamples, out) {
    if (pos.block_idx >= this.blocks.length) {
      out.mn = 0;
      out.mx = 0;
      return;
    }
    let block = this.blocks[pos.block_idx];
    if (block.len === 0) {
      out.mn = 0;
      out.mx = 0;
      return;
    }
    const acc = (o, a, b) => {
      if (a < o.mn) o.mn = a;
      if (b > o.mx) o.mx = b;
    };
    const ch = this;
    function scan_raw(blk, start, count) {
      let mn = 0x7fff,
        mx = -0x8000;
      const end = Math.min(start + count, blk.len);
      for (let i = start; i < end; i++) {
        const v = SliceI16.getSync(blk.samples, i);
        if (v < mn) mn = v;
        if (v > mx) mx = v;
      }
      return [mn, mx];
    }
    function gather(pIn, remaining, lvl, out) {
      let p = { block_idx: pIn.block_idx | 0, sample_idx: pIn.sample_idx | 0 };
      while (remaining > 0 && p.block_idx < ch.blocks.length) {
        const blk = ch.blocks[p.block_idx];
        const useLvl = Math.min(lvl, blk.luts.length - 1);
        const stride = blk.luts[useLvl].stride | 0;
        const finer = Math.max(0, useLvl - 1);
        const mod = p.sample_idx % stride;
        const head = Math.min(remaining, mod ? stride - mod : 0);
        if (head > 0) {
          if (useLvl === 0) {
            const r = scan_raw(blk, p.sample_idx, head);
            acc(out, r[0], r[1]);
          } else {
            const subStride = Math.max(1, (stride / LOD_FACTOR) | 0);
            const first = Math.floor(p.sample_idx / subStride);
            const items = Math.ceil(head / subStride);
            for (let i = 0; i < items; i++) {
              const idx = first + i;
              const a = SliceI16.getSync(blk.luts[finer].mins, idx);
              const b = SliceI16.getSync(blk.luts[finer].maxs, idx);
              acc(out, a, b);
            }
          }
          if (!ch.incrementSoundPos(p, head)) return;
          remaining -= head;
          if (remaining <= 0) break;
        }
        const curItem = Math.floor(p.sample_idx / stride);
        const itemsInBlock = Math.max(
          0,
          Math.floor((blk.len + stride - 1) / stride) - curItem,
        );
        const takeItems = Math.min(
          Math.floor(remaining / stride),
          itemsInBlock,
        );
        for (let i = 0; i < takeItems; i++) {
          const idx = curItem + i;
          const a = SliceI16.getSync(blk.luts[useLvl].mins, idx);
          const b = SliceI16.getSync(blk.luts[useLvl].maxs, idx);
          acc(out, a, b);
        }
        const adv = takeItems * stride;
        if (adv > 0) {
          if (!ch.incrementSoundPos(p, adv)) return;
          remaining -= adv;
          if (remaining <= 0) break;
        }
        if (remaining > 0) {
          if (useLvl === 0) {
            const take = Math.min(remaining, blk.len - p.sample_idx);
            if (take > 0) {
              const r = scan_raw(blk, p.sample_idx, take);
              acc(out, r[0], r[1]);
              if (!ch.incrementSoundPos(p, take)) return;
              remaining -= take;
            } else {
              if (!ch.incrementSoundPos(p, Math.min(remaining, stride))) return;
            }
          } else {
            const subStride = Math.max(1, (stride / LOD_FACTOR) | 0);
            const tailItems = Math.ceil(
              Math.min(remaining, blk.len - p.sample_idx) / subStride,
            );
            const first = Math.floor(p.sample_idx / subStride);
            for (let i = 0; i < tailItems; i++) {
              const idx = first + i;
              const a = SliceI16.getSync(blk.luts[finer].mins, idx);
              const b = SliceI16.getSync(blk.luts[finer].maxs, idx);
              acc(out, a, b);
            }
            const consumed = tailItems * subStride;
            if (consumed > 0) {
              if (!ch.incrementSoundPos(p, consumed)) return;
              remaining -= consumed;
            } else {
              if (!ch.incrementSoundPos(p, Math.min(remaining, stride))) return;
            }
          }
        }
      }
    }
    const startBlk = this.blocks[pos.block_idx];
    const baseLvl = startBlk
      ? this.pickLevelFor(Math.max(1, numSamples | 0), startBlk)
      : 0;
    const mm = { mn: 0x7fff, mx: -0x8000 };
    gather(
      { block_idx: pos.block_idx | 0, sample_idx: pos.sample_idx | 0 },
      numSamples | 0,
      baseLvl | 0,
      mm,
    );
    this.incrementSoundPos(pos, numSamples | 0);
    out.mn = mm.mn | 0;
    out.mx = mm.mx | 0;
  }

  /* Pixel-locked sampling (sync inner loop; assume prefetch done) */
  calc_display_data(startSampleIdxF, mins, maxs, widthPx, samplesPerPixel) {
    const len = this.getLength();
    if (!len) {
      mins.fill(0);
      maxs.fill(0);
      return;
    }

    const spp = Math.max(samplesPerPixel, 1.0 / 4096.0);
    const half = 0.5 * spp;

    // sub-SPP path (keep existing interpolation code)
    if (spp < 1.0) {
      const total = Math.max(0, len - 1) | 0;
      if (total === 0) {
        mins.fill(0);
        maxs.fill(0);
        return;
      }
      let scan = this.scanInit(Math.max(0, Math.floor(startSampleIdxF) | 0));
      for (let x = 0; x < widthPx; x++) {
        const s0 = startSampleIdxF + x * spp;
        const s1 = Math.min(total, s0 + spp);
        const i0 = Math.floor(s0) | 0,
          t0 = s0 - i0;
        this.scanAdvanceTo(scan, i0);
        const v0 = this.scanSampleAtSync(scan),
          n0 = this.scanPeekNextSync(scan);
        const y0 = v0 * (1.0 - t0) + n0 * t0;
        const i1 = Math.floor(s1) | 0,
          t1 = s1 - i1;
        const scan2 = { pos: { ...scan.pos }, abs: scan.abs };
        this.scanAdvanceTo(scan2, i1);
        const v1 = this.scanSampleAtSync(scan2),
          n1 = this.scanPeekNextSync(scan2);
        const y1 = v1 * (1.0 - t1) + n1 * t1;
        let mn = Math.round(Math.min(y0, y1)),
          mx = Math.round(Math.max(y0, y1));
        mn = Math.max(-32768, Math.min(32767, mn));
        mx = Math.max(-32768, Math.min(32767, mx));
        if (x > 0) {
          if (mn > maxs[x - 1]) {
            mins[x] = maxs[x - 1] + 1;
            maxs[x] = mx;
          } else if (mx < mins[x - 1]) {
            maxs[x] = mins[x - 1] - 1;
            mins[x] = mn;
          } else {
            mins[x] = mn;
            maxs[x] = mx;
          }
        } else {
          mins[x] = mn;
          maxs[x] = mx;
        }
      }
      return;
    }

    // === ≥1 SPP: exact pixel-locked windows per pixel (matches Rust) ===
    const firstCenter = Math.round(startSampleIdxF / spp) * spp;
    const clampI0 = (v) => Math.max(0, Math.min(len - 1, Math.floor(v)));
    const clampI1 = (v) => Math.max(1, Math.min(len, Math.floor(v)));

    let scan = this.scanInit(clampI0(firstCenter - half));
    const tmpPos = new SoundPos(0, 0);
    const out = { mn: 0, mx: 0 };

    for (let x = 0; x < widthPx; x++) {
      const center = firstCenter + x * spp;
      const i0 = clampI0(Math.round(center - half));
      let i1 = clampI1(Math.round(center + half));
      if (i1 <= i0) i1 = Math.min(len, i0 + 1);

      // advance scanner to the exact start of this pixel's window,
      // then compute min/max WITHOUT advancing the scanner itself.
      this.scanAdvanceTo(scan, i0);
      tmpPos.block_idx = scan.pos.block_idx;
      tmpPos.sample_idx = scan.pos.sample_idx;

      this.calc_min_max_for_range_lod_sync(tmpPos, (i1 - i0) | 0, out);

      const mn = out.mn | 0,
        mx = out.mx | 0;
      if (x > 0) {
        if (mn > maxs[x - 1]) {
          mins[x] = (maxs[x - 1] | 0) + 1;
          maxs[x] = mx;
        } else if (mx < mins[x - 1]) {
          maxs[x] = (mins[x - 1] | 0) - 1;
          mins[x] = mn;
        } else {
          mins[x] = mn;
          maxs[x] = mx;
        }
      } else {
        mins[x] = mn;
        maxs[x] = mx;
      }
    }
  }

  /* Recursive LOD gather (async due to paging) */
  async calcMinMaxForRangeLod(pos, numSamples, out) {
    if (pos.block_idx >= this.blocks.length) {
      out.mn = 0;
      out.mx = 0;
      return;
    }
    let block = this.blocks[pos.block_idx];
    if (block.len === 0) {
      out.mn = 0;
      out.mx = 0;
      return;
    }

    let mn = 0x7fff,
      mx = -0x8000;
    const acc = (a, b) => {
      if (a < mn) mn = a;
      if (b > mx) mx = b;
    };

    const scanRaw = async (blk, start, count) => {
      const end = Math.min(start + count, blk.len);
      await SliceI16.prefetchRange(blk.samples, start, end - start);
      let imn = 0x7fff,
        imx = -0x8000;
      for (let i = start; i < end; i++) {
        const v = await SliceI16.get(blk.samples, i);
        if (v < imn) imn = v;
        if (v > imx) imx = v;
      }
      return [imn, imx];
    };

    const gather = async (ch, p_in, remaining_in, lvl_idx) => {
      let p = new SoundPos(p_in.block_idx, p_in.sample_idx);
      let remaining = remaining_in | 0;
      let blk = ch.blocks[p.block_idx];
      const lvl = Math.min(lvl_idx, blk.luts.length - 1);
      const stride = blk.luts[lvl].stride | 0;
      const finer = Math.max(0, (lvl - 1) | 0);

      // 1) head to align to stride boundary
      const boundary = Math.floor((p.sample_idx + stride) / stride) * stride;
      const head = Math.min(Math.max(0, boundary - p.sample_idx), remaining);
      if (head > 0) {
        if (lvl === 0) {
          const [a, b] = await scanRaw(blk, p.sample_idx, head);
          acc(a, b);
        } else {
          await gather(ch, p, head, finer);
        }
        if (!ch.incrementSoundPos(p, head)) return;
        blk = ch.blocks[p.block_idx];
        remaining -= head;
      }
      if (remaining === 0) return;

      // 2) full items at this level
      const curItem = Math.floor(p.sample_idx / stride) | 0;
      const itemsInBlk = Math.max(
        0,
        Math.floor((blk.len + stride - 1) / stride) - curItem,
      );
      const takeItems = Math.min(Math.floor(remaining / stride), itemsInBlk);
      if (takeItems > 0) {
        await SliceI16.prefetchRange(blk.luts[lvl].mins, curItem, takeItems);
        await SliceI16.prefetchRange(blk.luts[lvl].maxs, curItem, takeItems);
        for (let i = 0; i < takeItems; i++) {
          const idx = curItem + i;
          const a = await SliceI16.get(blk.luts[lvl].mins, idx);
          const b = await SliceI16.get(blk.luts[lvl].maxs, idx);
          acc(a, b);
        }
        const adv = takeItems * stride;
        if (!ch.incrementSoundPos(p, adv)) return;
        blk = ch.blocks[p.block_idx];
        remaining -= adv;
      }
      if (remaining === 0) return;

      // 3) tail
      if (lvl === 0) {
        let rem = remaining,
          tp = new SoundPos(p.block_idx, p.sample_idx),
          tblk = blk;
        while (rem > 0) {
          const avail = Math.max(0, tblk.len - tp.sample_idx);
          const take = Math.min(rem, avail);
          if (take === 0) break;
          const [a, b] = await scanRaw(tblk, tp.sample_idx, take);
          acc(a, b);
          rem -= take;
          if (rem === 0) break;
          if (!ch.incrementSoundPos(tp, take)) break;
          tblk = ch.blocks[tp.block_idx];
        }
      } else {
        await gather(ch, p, remaining, finer);
      }
    };

    const lvl = this.pickLevelFor(numSamples, block);
    await gather(
      this,
      new SoundPos(pos.block_idx, pos.sample_idx),
      numSamples | 0,
      lvl,
    );
    // advance pos for caller iteration
    this.incrementSoundPos(pos, numSamples | 0);
    out.mn = mn | 0;
    out.mx = mx | 0;
  }

  /* Pixel-locked sampling to prevent shimmer */
  async calcDisplayData(startSampleIdxF, mins, maxs, widthPx, samplesPerPixel) {
    const len = this.getLength();
    if (!len) {
      mins.fill(0);
      maxs.fill(0);
      return;
    }
    const spp = Math.max(samplesPerPixel, 1.0 / 4096.0);
    const half = 0.5 * spp;
    const firstCenter = Math.round(startSampleIdxF / spp) * spp;
    const clampI0 = (v) => Math.max(0, Math.min(len - 1, Math.floor(v)));
    const clampI1 = (v) => Math.max(1, Math.min(len, Math.floor(v)));

    const start0 = clampI0(firstCenter - half);
    let scan = this.scanInit(start0);

    const tmpPos = new SoundPos(0, 0);
    const out = { mn: 0, mx: 0 };

    for (let x = 0; x < widthPx; x++) {
      const center = firstCenter + x * spp;
      const i0 = clampI0(Math.round(center - half));
      let i1 = clampI1(Math.round(center + half));
      if (i1 <= i0) i1 = Math.min(len, i0 + 1);

      this.scanAdvanceTo(scan, i0);
      tmpPos.block_idx = scan.pos.block_idx;
      tmpPos.sample_idx = scan.pos.sample_idx;

      await this.calcMinMaxForRangeLod(tmpPos, i1 - i0, out);
      let mn = out.mn | 0,
        mx = out.mx | 0;

      if (x > 0) {
        if (mn > maxs[x - 1]) {
          mins[x] = (maxs[x - 1] | 0) + 1;
          maxs[x] = mx;
        } else if (mx < mins[x - 1]) {
          maxs[x] = (mins[x - 1] | 0) - 1;
          mins[x] = mn;
        } else {
          mins[x] = mn;
          maxs[x] = mx;
        }
      } else {
        mins[x] = mn;
        maxs[x] = mx;
      }
    }
  }
}

/* ------------------------------- Sound Object ------------------------------- */

class Sound {
  constructor() {
    this.channels = [];
    this.num_channels = 0;
    this.sample_rate = 44100;
    this.filename = "";
  }
  static newEmpty() {
    return new Sound();
  }

  /* Streaming SWC1 cache builder (to Blob + Cache API) */
  static async fromAudioBuffer(abuf, nameHint = "audio") {
    const nch = Math.min(2, abuf.numberOfChannels | 0);
    const sr = abuf.sampleRate | 0;

    // Hash key based on PCM (first 2MB), length, sr, nch
    const sampleCount = abuf.length | 0;
    const firstChan = abuf.getChannelData(0);
    const sliceLen = Math.min(sampleCount, 2_000_000);
    const tmp = new Float32Array(sliceLen);
    tmp.set(firstChan.subarray(0, sliceLen));
    const hash = await sha256Hex(new Uint8Array(tmp.buffer));

    // Cache lookup
    const existing = await swc_cacheMatch(hash);
    let swcBlob, swcUrl;
    if (existing) {
      swcBlob = existing.blob;
      swcUrl = existing.url;
    } else {
      const builder = new CacheBuilder(nch, sr);
      // stream through per-frame (interleaved per channel)
      const bufs = [];
      for (let ch = 0; ch < nch; ch++) bufs.push(abuf.getChannelData(ch));

      // Convert to i16 and feed in blocks
      const frames = abuf.length | 0;
      for (let i = 0; i < frames; i++) {
        for (let ch = 0; ch < nch; ch++) {
          let v = Math.max(-1, Math.min(1, bufs[ch][i]));
          const s = (v * SAMPLE_MAX_V) | 0;
          builder.pushSample(ch, s);
        }
        // Yield occasionally to keep UI responsive
        if ((i & 0x7fff) === 0) await new Promise(requestAnimationFrame);
      }
      swcBlob = await builder.finish(); // Blob of SWC1
      swcUrl = await swc_cachePut(hash, swcBlob);
    }

    // Map SWC1 (paged)
    const sound = Sound.newEmpty();
    sound.num_channels = nch;
    sound.sample_rate = sr;
    sound.filename = nameHint;
    sound.channels = Array.from({ length: nch }, () => new SoundChannel());
    await sound.tryMapExistingCacheFromBlob(swcBlob);
    return sound;
  }

  async tryMapExistingCacheFromBlob(blob) {
    // helper to read a small slice
    const readSlice = async (off, bytes) => {
      const ab = await blob.slice(off, off + bytes).arrayBuffer();
      return new DataView(ab);
    };

    let off = 0;

    // magic
    let dv = await readSlice(off, 4);
    off += 4;
    if (
      String.fromCharCode(
        dv.getUint8(0),
        dv.getUint8(1),
        dv.getUint8(2),
        dv.getUint8(3),
      ) !== "SWC1"
    )
      throw new Error("bad cache magic");

    dv = await readSlice(off, 4);
    off += 4;
    const ver = dv.getUint32(0, true);
    if (ver !== 1) throw new Error("bad cache version");

    dv = await readSlice(off, 16);
    off += 16;
    const nch = dv.getUint32(0, true) | 0;
    const sr = dv.getUint32(4, true) | 0;
    const _base = dv.getUint32(8, true) | 0;
    const _fac = dv.getUint32(12, true) | 0;
    if (nch !== this.num_channels || sr !== this.sample_rate)
      throw new Error("cache/audio mismatch");

    for (let ch = 0; ch < nch; ch++) {
      dv = await readSlice(off, 4);
      off += 4;
      const bcount = dv.getUint32(0, true) | 0;
      const mappedBlocks = [];
      for (let bi = 0; bi < bcount; bi++) {
        dv = await readSlice(off, 4);
        off += 4;
        const len = dv.getUint32(0, true) | 0;
        const pcm_off = off;
        const pcm_bytes = len * 2;
        off += pcm_bytes;

        dv = await readSlice(off, 4);
        off += 4;
        const nlv = dv.getUint32(0, true) | 0;
        const luts = [];
        for (let li = 0; li < nlv; li++) {
          dv = await readSlice(off, 8);
          off += 8;
          const stride = dv.getUint32(0, true) | 0;
          const items = dv.getUint32(4, true) | 0;

          const mins_off = off;
          const mins_bytes = items * 2;
          off += mins_bytes;
          const maxs_off = off;
          const maxs_bytes = items * 2;
          off += maxs_bytes;

          const minsSlice = SliceI16.Paged(
            new PagedI16(
              new BlobPageProvider(blob, mins_off, items),
              items,
              LUT_PAGE_ITEMS,
              LUT_CACHE_PAGES,
            ),
          );
          const maxsSlice = SliceI16.Paged(
            new PagedI16(
              new BlobPageProvider(blob, maxs_off, items),
              items,
              LUT_PAGE_ITEMS,
              LUT_CACHE_PAGES,
            ),
          );
          luts.push(new LutLevelSlice(stride, minsSlice, maxsSlice));
        }

        const blockPages = Math.max(
          1,
          Math.floor((len + PCM_PAGE_SAMPLES - 1) / PCM_PAGE_SAMPLES),
        );
        const pcmCapacity = Math.min(PCM_CACHE_PAGES, Math.max(1, blockPages));
        const pcmSlice = SliceI16.Paged(
          new PagedI16(
            new BlobPageProvider(blob, pcm_off, len),
            len,
            PCM_PAGE_SAMPLES,
            pcmCapacity,
          ),
        );

        const b = new SampleBlock();
        b.samples = pcmSlice;
        b.len = len | 0;
        b.luts = luts;
        mappedBlocks.push(b);
      }
      const total_len = mappedBlocks.reduce((s, b) => s + (b.len | 0), 0) | 0;
      const channel = new SoundChannel();
      channel.blocks = mappedBlocks;
      channel.total_len = total_len;
      this.channels[ch] = channel;
    }
  }
}

/* ---------------------------- Streaming CacheBuilder ------------------------ */

class ChannelTmp {
  constructor() {
    this.chunks = []; // accumulate chunks as ArrayBuffers (will be concatenated)
    this.blocks = 0;
  }
  push(buf) {
    this.chunks.push(buf);
  }
  concat() {
    const size = this.chunks.reduce((s, b) => s + b.byteLength, 0);
    const out = new Uint8Array(size);
    let o = 0;
    for (const b of this.chunks) {
      out.set(new Uint8Array(b), o);
      o += b.byteLength;
    }
    return out.buffer;
  }
}
class BlockState {
  constructor() {
    this.pcm = new Int16Array(0);
    this.pcmLen = 0;

    this.base_mins = new Int16Array(0);
    this.base_maxs = new Int16Array(0);
    this.cur_chunk_min = 0x7fff;
    this.cur_chunk_max = -0x8000;
    this.cur_in_chunk = 0;
  }
}
class CacheBuilder {
  constructor(nch, sample_rate) {
    this.nch = nch | 0;
    this.sample_rate = sample_rate | 0;
    this.chans = Array.from({ length: nch }, () => new ChannelTmp());
    this.state = Array.from({ length: nch }, () => new BlockState());
    // preallocate PCM for each block
    for (const st of this.state) {
      st.pcm = new Int16Array(SampleBlock.MAX_SAMPLES);
      st.base_mins = new Int16Array(1 << 15); // generous; grows dynamically below if needed
      st.base_maxs = new Int16Array(1 << 15);
      st.base_mins_len = 0;
      st.base_maxs_len = 0;
    }
  }
  _ensureBaseCapacity(st) {
    if (st.base_mins_len + 1 >= st.base_mins.length) {
      const nm = new Int16Array(st.base_mins.length * 2);
      nm.set(st.base_mins);
      st.base_mins = nm;
      const nx = new Int16Array(st.base_maxs.length * 2);
      nx.set(st.base_maxs);
      st.base_maxs = nx;
    }
  }
  pushSample(ch, v) {
    const st = this.state[ch];
    const idx = st.pcmLen;
    st.pcm[idx] = v | 0;
    st.pcmLen = idx + 1;

    // update current base-chunk
    if (v < st.cur_chunk_min) st.cur_chunk_min = v | 0;
    if (v > st.cur_chunk_max) st.cur_chunk_max = v | 0;
    st.cur_in_chunk++;
    if (st.cur_in_chunk === LOD_BASE) {
      this._ensureBaseCapacity(st);
      st.base_mins[st.base_mins_len++] = st.cur_chunk_min;
      st.base_maxs[st.base_maxs_len++] = st.cur_chunk_max;
      st.cur_chunk_min = 0x7fff;
      st.cur_chunk_max = -0x8000;
      st.cur_in_chunk = 0;
    }

    if (st.pcmLen === SampleBlock.MAX_SAMPLES) {
      this.flushBlock(ch);
    }
  }
  _u32le(v) {
    const b = new Uint8Array(4);
    new DataView(b.buffer).setUint32(0, v >>> 0, true);
    return b;
  }
  _i16leSlice(typed) {
    return new Uint8Array(typed.buffer, typed.byteOffset, typed.byteLength);
  }

  flushBlock(ch) {
    const st = this.state[ch];
    if (st.pcmLen === 0) return;

    // finalize tail chunk
    if (st.cur_in_chunk > 0) {
      this._ensureBaseCapacity(st);
      st.base_mins[st.base_mins_len++] = st.cur_chunk_min;
      st.base_maxs[st.base_maxs_len++] = st.cur_chunk_max;
      st.cur_chunk_min = 0x7fff;
      st.cur_chunk_max = -0x8000;
      st.cur_in_chunk = 0;
    }

    // compact base arrays
    const mins0 = st.base_mins.subarray(0, st.base_mins_len);
    const maxs0 = st.base_maxs.subarray(0, st.base_maxs_len);

    // coarser levels
    const levels = [];
    if (mins0.length) {
      let stride = LOD_BASE | 0;
      let mins = new Int16Array(mins0);
      let maxs = new Int16Array(maxs0);
      levels.push({
        stride,
        mins: new Int16Array(mins),
        maxs: new Int16Array(maxs),
      });
      while (levels.length < LOD_MAX_LEVELS) {
        const prevItems = mins.length | 0;
        if (!prevItems) break;
        const items = Math.floor((prevItems + LOD_FACTOR - 1) / LOD_FACTOR);
        stride = (stride * LOD_FACTOR) | 0;
        if (!items) break;
        if (items === 1) {
          let mn = 0x7fff,
            mx = -0x8000;
          for (let j = 0; j < prevItems; j++) {
            const a = mins[j];
            if (a < mn) mn = a;
            const b = maxs[j];
            if (b > mx) mx = b;
          }
          levels.push({
            stride,
            mins: Int16Array.of(mn),
            maxs: Int16Array.of(mx),
          });
          break;
        }
        const nmins = new Int16Array(items);
        nmins.fill(0x7fff);
        const nmaxs = new Int16Array(items);
        nmaxs.fill(-0x8000);
        for (let i = 0; i < items; i++) {
          const base = i * LOD_FACTOR,
            end = Math.min(base + LOD_FACTOR, prevItems);
          let mn = 0x7fff,
            mx = -0x8000;
          for (let j = base; j < end; j++) {
            const a = mins[j];
            if (a < mn) mn = a;
            const b = maxs[j];
            if (b > mx) mx = b;
          }
          nmins[i] = mn;
          nmaxs[i] = mx;
        }
        mins = nmins;
        maxs = nmaxs;
        levels.push({
          stride,
          mins: new Int16Array(mins),
          maxs: new Int16Array(maxs),
        });
      }
    }

    // Serialize block: [len][pcm][nlv][levels...]
    const len_u32 = this._u32le(st.pcmLen);
    const pcmBytes = new Uint8Array(st.pcm.buffer, 0, st.pcmLen * 2);
    const nlv_u32 = this._u32le(levels.length);

    // levels size
    let levelsSize = 0;
    for (const L of levels)
      levelsSize += 4 + 4 + L.mins.length * 2 + L.maxs.length * 2;

    const out = new Uint8Array(4 + pcmBytes.byteLength + 4 + levelsSize);
    let o = 0;
    out.set(len_u32, o);
    o += 4;
    out.set(pcmBytes, o);
    o += pcmBytes.byteLength;
    out.set(nlv_u32, o);
    o += 4;

    for (const L of levels) {
      out.set(this._u32le(L.stride), o);
      o += 4;
      out.set(this._u32le(L.mins.length), o);
      o += 4;
      out.set(this._i16leSlice(L.mins), o);
      o += L.mins.length * 2;
      out.set(this._i16leSlice(L.maxs), o);
      o += L.maxs.length * 2;
    }

    this.chans[ch].push(out.buffer);
    this.chans[ch].blocks++;

    // reset block state
    st.pcmLen = 0;
    st.base_mins_len = 0;
    st.base_maxs_len = 0;
  }

  async finish() {
    // flush all channels
    for (let ch = 0; ch < this.nch; ch++) this.flushBlock(ch);

    // assemble final SWC1
    const heads = [];
    // header: "SWC1" + u32[1, nch, sample_rate, LOD_BASE, LOD_FACTOR]
    const header = new Uint8Array(4 + 5 * 4);
    header[0] = 0x53;
    header[1] = 0x57;
    header[2] = 0x43;
    header[3] = 0x31; // SWC1
    new DataView(header.buffer).setUint32(4, 1, true);
    new DataView(header.buffer).setUint32(8, this.nch, true);
    new DataView(header.buffer).setUint32(12, this.sample_rate, true);
    new DataView(header.buffer).setUint32(16, LOD_BASE, true);
    new DataView(header.buffer).setUint32(20, LOD_FACTOR, true);

    // Per-channel: [block_count][stream...]
    const chanBuffers = [];
    for (let ch = 0; ch < this.nch; ch++) {
      const bcount = this.chans[ch].blocks | 0;
      const bc = new Uint8Array(4);
      new DataView(bc.buffer).setUint32(0, bcount, true);
      chanBuffers.push(bc);
      chanBuffers.push(this.chans[ch].concat());
    }

    const blob = new Blob([header, ...chanBuffers], {
      type: "application/octet-stream",
    });
    return blob;
  }
}

/* --------------------------- Asset Bank (pluggable) ------------------------- */
/* Minimal interface:
     - getClipSound(clip): returns Sound if cached/ready; kicks off async load
       if needed and returns null for now. When a load completes, it calls the
       supplied onReady() callback so the UI can re-render.
     - registerSound(key, sound): manually seed an asset (optional).
   Backing store is intentionally abstract: you can later swap fetch/decode
   logic without touching callers. */
class AssetBank {
  constructor(audioContext, onReady) {
    this.actx = audioContext;
    this.onReady = onReady;
    // One map is enough since we just need a unique key per clip.
    // Key can be clip.assetId or clip.srcUrl.
    this._entries = new Map(); // key -> { sound?:Sound, loading?:boolean, error?:any }
  }
  _keyFromClip(clip) {
    return clip?.assetId ?? clip?.srcUrl ?? null;
  }
  registerSound(key, sound) {
    if (!key || !sound) return;
    this._entries.set(key, { sound, loading: false });
  }
  getClipSound(clip) {
    const key = this._keyFromClip(clip);
    if (!key) return null;
    const entry = this._entries.get(key);
    if (entry?.sound) return entry.sound;
    if (!entry) this._entries.set(key, { loading: false });
    const e = this._entries.get(key);
    if (!e.loading) {
      e.loading = true;
      this._loadClip(clip)
        .then((sound) => {
          e.sound = sound;
          e.loading = false;
          this.onReady?.();
        })
        .catch((err) => {
          e.error = err;
          e.loading = false;
          console.error("Asset load failed:", key, err);
        });
    }
    return null;
  }
  async _loadClip(clip) {
    // If a future backend provides a Sound directly, respect it.
    if (clip && clip._providedSound) return clip._providedSound;

    // Construct URL from clipId if available, otherwise use srcUrl
    let audioUrl = clip.srcUrl;
    if (!audioUrl && clip.assetId) {
      // Try .m4a first, then .opus fallback (based on console logs)
      audioUrl = `https://cdn1.suno.ai/${clip.assetId}.m4a`;
    }

    if (!audioUrl) throw new Error("No srcUrl or assetId for clip");

    try {
      const res = await fetch(audioUrl, { mode: "cors", credentials: "omit" });
      if (!res.ok && audioUrl.endsWith(".m4a")) {
        // Fallback to .opus if .m4a fails
        audioUrl = `https://cdn1.suno.ai/${clip.assetId}.opus`;
        const res2 = await fetch(audioUrl, {
          mode: "cors",
          credentials: "omit",
        });
        if (!res2.ok) throw new Error(`HTTP ${res2.status} for ${audioUrl}`);
        const ab = await res2.arrayBuffer();
        const audioBuf = await this.actx.decodeAudioData(ab.slice(0));
        return await Sound.fromAudioBuffer(audioBuf, clip.name || "clip");
      }
      if (!res.ok) throw new Error(`HTTP ${res.status} for ${audioUrl}`);

      const ab = await res.arrayBuffer();
      // Safari needs a copy; use .slice(0) to force one.
      const audioBuf = await this.actx.decodeAudioData(ab.slice(0));
      return await Sound.fromAudioBuffer(audioBuf, clip.name || "clip");
    } catch (error) {
      throw new Error(
        `Failed to load audio for clip ${clip.name}: ${error.message}`,
      );
    }
  }
}

/* ------------------------------ Lane & Helpers ------------------------------ */

const DisplayStyle = { Split: 0, Mono: 1 };

class Lane {
  constructor(kind, payload) {
    this.kind = kind;
    this.payload = payload;
  } // 'Channel' or 'Mono'
  static Channel(ch) {
    return new Lane("Channel", ch);
  }
  static MonoMix(chs) {
    return new Lane("Mono", chs);
  }

  fillPixelExtents(
    startSampleIdxF,
    width,
    samplesPerPixel,
    tmp_mins,
    tmp_maxs,
    accum_mins,
    accum_maxs,
  ) {
    // Use the provided arrays as-is; do not touch `.length`
    const w = Math.min(width, accum_mins.length, accum_maxs.length);

    for (let i = 0; i < w; i++) {
      accum_mins[i] = 0x7fff;
      accum_maxs[i] = -0x8000;
    }

    if (this.kind === "Channel") {
      this.payload.calc_display_data(
        startSampleIdxF,
        tmp_mins,
        tmp_maxs,
        w,
        samplesPerPixel,
      );
      for (let x = 0; x < w; x++) {
        accum_mins[x] = tmp_mins[x];
        accum_maxs[x] = tmp_maxs[x];
      }
    } else {
      const chs = this.payload;
      const n = Math.max(1, chs.length) | 0;
      const sumMin = new Int32Array(w);
      const sumMax = new Int32Array(w);
      for (const ch of chs) {
        ch.calc_display_data(
          startSampleIdxF,
          tmp_mins,
          tmp_maxs,
          w,
          samplesPerPixel,
        );
        for (let x = 0; x < w; x++) {
          sumMin[x] += tmp_mins[x];
          sumMax[x] += tmp_maxs[x];
        }
      }
      for (let x = 0; x < w; x++) {
        const mn = (sumMin[x] / n) | 0,
          mx = (sumMax[x] / n) | 0;
        accum_mins[x] = Math.min(mn, mx);
        accum_maxs[x] = Math.max(mn, mx);
      }
    }
  }

  evalFractionalSync(sfrac) {
    const i = Math.max(0, Math.floor(sfrac) | 0);
    const t = sfrac - i;
    if (this.kind === "Channel") {
      const ch = this.payload;
      const sc = ch.scanInit(i);
      ch.scanAdvanceTo(sc, i);
      const v0 = ch.scanSampleAtSync(sc);
      const v1 = ch.scanPeekNextSync(sc);
      return (1.0 - t) * v0 + t * v1;
    } else {
      const chs = this.payload;
      let sum = 0.0;
      for (const ch of chs) {
        const sc = ch.scanInit(i);
        ch.scanAdvanceTo(sc, i);
        const v0 = ch.scanSampleAtSync(sc);
        const v1 = ch.scanPeekNextSync(sc);
        sum += (1.0 - t) * v0 + t * v1;
      }
      return sum / Math.max(1, chs.length);
    }
  }

  /* no longer used (sync path now) */
  *iterSamples(_s0, _s1) {
    return;
  }
}

/* Smooth only the envelope seen in columns mode (zoomed out).
   We smooth center=(min+max)/2 and radius=(max-min)/2 with a sliding
   window average (box filter) using prefix sums → O(n).
   outMins/outMaxs are Int16Arrays ready for spansFromExtents. */
function smoothEnvelopeBox(mins, maxs, outMins, outMaxs, radiusPx, psC, psR) {
  const n = mins.length | 0;
  if (!n || radiusPx <= 0) {
    outMins.set(mins);
    outMaxs.set(maxs);
    return;
  }

  // Build prefix sums of center and radius: ps[0]=0, ps[i+1]=ps[i]+val[i]
  psC[0] = 0.0;
  psR[0] = 0.0;
  for (let i = 0; i < n; i++) {
    const c = 0.5 * (mins[i] + maxs[i]);
    const r = 0.5 * (maxs[i] - mins[i]);
    psC[i + 1] = psC[i] + c;
    psR[i + 1] = psR[i] + r;
  }

  // Slightly less smoothing on radius → keeps waveform "body" from thinning
  const radC = radiusPx | 0;
  const radR = Math.max(1, Math.floor(radiusPx * 0.5));

  let prevMn = 0,
    prevMx = 0;
  for (let i = 0; i < n; i++) {
    let a = i - radC;
    if (a < 0) a = 0;
    let b = i + radC + 1;
    if (b > n) b = n;
    const cntC = b - a;
    const c = (psC[b] - psC[a]) / Math.max(1, cntC);

    let ar = i - radR;
    if (ar < 0) ar = 0;
    let br = i + radR + 1;
    if (br > n) br = n;
    const cntR = br - ar;
    const r = (psR[br] - psR[ar]) / Math.max(1, cntR);

    let mn = Math.round(c - r);
    let mx = Math.round(c + r);

    // Preserve continuity constraint similar to calc_display_data
    if (i > 0) {
      if (mn > prevMx) mn = prevMx + 1;
      else if (mx < prevMn) mx = prevMn - 1;
    }

    // Clamp to i16
    if (mn < -32768) mn = -32768;
    else if (mn > 32767) mn = 32767;
    if (mx < -32768) mx = -32768;
    else if (mx > 32767) mx = 32767;

    outMins[i] = mn | 0;
    outMaxs[i] = mx | 0;
    prevMn = mn;
    prevMx = mx;
  }
}

/* Build spans (per-pixel vertical strips) */
function spansFromExtents(y_mid, v_zoom_ratio, width, height_px, mins, maxes) {
  const spans = new Float32Array(width * 2); // [yMin,yMax] per instance
  const MIN_THICKNESS_PX = 1.5; // minimum visible thickness for envelope
  for (let x = 0; x < width; x++) {
    const maxv = maxes[x],
      minv = mins[x];
    const y0 = y_mid - maxv * v_zoom_ratio;
    const y1 = y_mid - minv * v_zoom_ratio;
    let yMin = Math.max(0, Math.min(y0, y1));
    let yMax = Math.min(height_px, Math.max(y0, y1));

    // Ensure minimum thickness so envelope stays visible when zoomed in
    const thickness = yMax - yMin;
    if (thickness < MIN_THICKNESS_PX) {
      const expand = (MIN_THICKNESS_PX - thickness) * 0.5;
      yMin = Math.max(0, yMin - expand);
      yMax = Math.min(height_px, yMax + expand);
    }

    const i = x * 2;
    spans[i] = yMin;
    spans[i + 1] = yMax;
  }
  return spans;
}

/* ------------------------ DAW Timeline (beats-based) ------------------------ */
class DawClip {
  constructor(raw, markersRegistry) {
    this.name = raw.name || "";
    this.startBeats = +raw.startBeats || 0;
    this.endBeats = +raw.endBeats || 0;
    this.readStartBeats = +raw.readStartBeats || 0; // where to start reading from the asset, in beats
    this.color = raw.color || null;
    // Identify the source asset for this clip (flexible to different JSON shapes)
    this.assetId =
      raw.assetId ??
      raw.asset_id ??
      raw.asset?.id ??
      raw.audioAssetId ??
      raw.clipId ??
      null;
    this.srcUrl =
      raw.srcUrl ?? raw.url ?? raw.audioUrl ?? raw.asset?.url ?? null;
    this.warp =
      raw.warp && raw.warp.enabled
        ? {
            enabled: true,
            markers: markersRegistry?.[raw.warp.markersHash] || null,
          }
        : { enabled: false, markers: null };
  }
}
class DawTrack {
  constructor(raw, markersRegistry) {
    this.id = raw.id;
    this.name = raw.name || "";
    this.color = raw.color || "#3498db";
    this.height = Math.max(24, raw.height || 88); // CSS px
    this.clips = (raw.clips || []).map((c) => new DawClip(c, markersRegistry));
  }
}
class DawTimeline {
  constructor(project, sampleRate) {
    const st = project?.state || {};
    this.sampleRate = sampleRate || 44100;
    this.bps = st?.timing?.fallbackBPS || 2; // beats per second
    const reg = st?.markersRegistry || {};
    this.tracks = (st.tracks || []).map((t) => new DawTrack(t, reg));
    let maxBeat = 0;
    for (const tr of this.tracks)
      for (const c of tr.clips) if (c.endBeats > maxBeat) maxBeat = c.endBeats;
    this.totalBeats = maxBeat;
  }
}

/* Catmull–Rom curve + dots builder */
function buildLaneDotsAndCurve(
  lane,
  left_px,
  width_px,
  h_offset,
  h_zoom_ratio,
  s0,
  s1,
  y_mid,
  v_zoom_ratio,
  sample_dx_px,
  dots,
  outLines,
  sampleStep = 1,
) {
  const x_min = left_px - 4.0;
  const x_max = left_px + width_px + 4.0;
  const pts = [];
  sampleStep = Math.max(1, sampleStep | 0);
  if (lane.kind === "Channel") {
    const ch = lane.payload;
    let remaining = (s1 - s0) | 0;
    let pos = ch.getSoundPosFromSampleIdx(s0 | 0);
    let abs = s0 | 0;
    while (remaining > 0 && pos.block_idx < ch.blocks.length) {
      const block = ch.blocks[pos.block_idx];
      const avail = Math.max(0, block.len - pos.sample_idx);
      const take = Math.min(remaining, avail);
      // prefetch page(s) for this slice (no await to keep frame fluid)
      SliceI16.prefetchRange(block.samples, pos.sample_idx, take);
      for (let j = 0; j < take; j += sampleStep) {
        const s = abs + j;
        const x = left_px + (s - h_offset) / h_zoom_ratio;
        if (x < x_min || x > x_max) continue;
        const v = SliceI16.getSync(block.samples, pos.sample_idx + j);
        const y = y_mid - v * v_zoom_ratio;
        dots.push(x, y);
        pts.push([x, y]);
      }
      remaining -= take;
      abs += take;
      if (!ch.incrementSoundPos(pos, take)) break;
    }
  } else {
    // Mono mix: step by sampleStep
    const chs = lane.payload;
    const scans = chs.map((c) => c.getSoundPosFromSampleIdx(s0 | 0));
    let abs = s0 | 0;
    for (let s = s0; s < s1; s += sampleStep) {
      let sum = 0,
        n = 0;
      for (let ci = 0; ci < chs.length; ci++) {
        const ch = chs[ci];
        const pos = scans[ci];
        if (pos.block_idx >= ch.blocks.length) continue;
        const blk = ch.blocks[pos.block_idx];
        if (pos.sample_idx >= blk.len) {
          ch.incrementSoundPos(pos, sampleStep);
          continue;
        }
        SliceI16.prefetchRange(blk.samples, pos.sample_idx, 1);
        sum += SliceI16.getSync(blk.samples, pos.sample_idx);
        n++;
        ch.incrementSoundPos(pos, sampleStep);
      }
      if (n > 0) {
        const x = left_px + (abs - h_offset) / h_zoom_ratio;
        if (x >= x_min && x <= x_max) {
          const y = y_mid - Math.round(sum / n) * v_zoom_ratio;
          dots.push(x, y);
          pts.push([x, y]);
        }
      }
      abs += sampleStep;
    }
  }
  if (sample_dx_px >= 1.0 && pts.length >= 2) {
    const s_left = h_offset;
    const s_right = h_offset + width_px * h_zoom_ratio;
    const x_left = left_px;
    const x_right = left_px + width_px;

    const y_left = y_mid - lane.evalFractionalSync(s_left) * v_zoom_ratio;
    const y_right = y_mid - lane.evalFractionalSync(s_right) * v_zoom_ratio;
    pts.unshift([x_left, y_left]);
    pts.push([x_right, y_right]);

    if (pts.length >= 4) {
      const seg_px = 6.0;
      // Cap subdivision to reduce fragment work during pans
      const steps_per_edge = Math.min(
        3,
        Math.max(1, Math.ceil(sample_dx_px / seg_px)),
      );
      let prev = pts[0];
      for (let i = 0; i < pts.length - 1; i++) {
        const p0 = i === 0 ? pts[0] : pts[i - 1];
        const p1 = pts[i],
          p2 = pts[i + 1],
          p3 = i + 2 < pts.length ? pts[i + 2] : pts[i + 1];
        for (let s = 1; s <= steps_per_edge; s++) {
          const t = s / steps_per_edge,
            t2 = t * t,
            t3 = t2 * t;
          const x =
            0.5 *
            (2 * p1[0] +
              (-p0[0] + p2[0]) * t +
              (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 +
              (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3);
          const y =
            0.5 *
            (2 * p1[1] +
              (-p0[1] + p2[1]) * t +
              (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 +
              (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3);
          outLines.push(prev[0], prev[1], x, y);
          prev = [x, y];
        }
      }
    } else {
      for (let i = 0; i < pts.length - 1; i++)
        outLines.push(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]);
    }
  }
}

/* ------------------------------- WebGL2 Setup ------------------------------- */

const GLSL = {
  /* Columns: per-instance (yMin,yMax) → instanced 1px wide quads */
  colsVS: `#version 300 es
  precision highp float;
  layout(location=0) in float aYMin; /* per-instance */
  layout(location=1) in float aYMax; /* per-instance */
  uniform vec2 uViewport;
  uniform float uXOff;
  uniform vec4 uTint;
  out vec4 vColor;
  vec2 px2ndc(vec2 p){ return vec2( (p.x/uViewport.x)*2.0 - 1.0, 1.0 - (p.y/uViewport.y)*2.0 ); }
  void main(){
    /* 6 verts per instance to form 2 triangles */
    float x0 = uXOff + float(gl_InstanceID);
    float x1 = x0 + 1.0;
    float y0 = aYMin;
    float y1 = aYMax;
    vec2 p;
    int v = gl_VertexID % 6;
    if (v==0) p=vec2(x0,y0);
    else if (v==1) p=vec2(x1,y0);
    else if (v==2) p=vec2(x1,y1);
    else if (v==3) p=vec2(x0,y0);
    else if (v==4) p=vec2(x1,y1);
    else           p=vec2(x0,y1);
    gl_Position = vec4(px2ndc(p), 0.0, 1.0);
    vColor = uTint;
  }`,
  colsFS: `#version 300 es
  precision highp float;
  in vec4 vColor; out vec4 o; void main(){ o=vColor; }`,

  /* Rects: dynamic vertices */
  rectVS: `#version 300 es
  precision highp float;
  layout(location=0) in vec2 aPosPx;
  uniform vec2 uViewport; uniform vec4 uTint;
  out vec4 vTint;
  vec2 px2ndc(vec2 p){ return vec2( (p.x/uViewport.x)*2.0 - 1.0, 1.0 - (p.y/uViewport.y)*2.0 ); }
  void main(){ gl_Position=vec4(px2ndc(aPosPx),0.0,1.0); vTint=uTint; }`,
  rectFS: `#version 300 es
  precision highp float; in vec4 vTint; out vec4 o; void main(){ o=vTint; }`,

  /* Circles: signed distance in pixel space for perfect AA dots */
  circleVS: `#version 300 es
  precision highp float;
  layout(location=0) in float aCx;
  layout(location=1) in float aCy;
  uniform vec2 uViewport;
  uniform float uSampleSpacingPx;
  uniform vec4 uTint;
  out vec2 vDPx; out float vRadius; out vec4 vTint;
  vec2 px2ndc(vec2 p){ return vec2( (p.x/uViewport.x)*2.0 - 1.0, 1.0 - (p.y/uViewport.y)*2.0 ); }
  void main(){
    int v = gl_VertexID % 6;
    vec2 offs = (v==0? vec2(-1.0,-1.0) :
                v==1? vec2( 1.0,-1.0) :
                v==2? vec2( 1.0, 1.0) :
                v==3? vec2(-1.0,-1.0) :
                v==4? vec2( 1.0, 1.0) : vec2(-1.0, 1.0));
    float r = min(0.5*uSampleSpacingPx, 2.0); // was 3.0 - smaller max radius
    float extent = r + 1.0;                     // was r + 2.0 - tighter quads
    vec2 p = vec2(aCx, aCy) + offs * extent;
    gl_Position = vec4(px2ndc(p), 0.0, 1.0);
    vDPx = offs * extent;
    vRadius = r;
    vTint = uTint;
  }`,
  circleFS: `#version 300 es
  precision highp float;
  in vec2 vDPx; in float vRadius; in vec4 vTint;
  out vec4 o;
  void main(){
    float d = length(vDPx);
    float fw = fwidth(d);
    float alpha = 1.0 - smoothstep(vRadius - fw, vRadius + fw, d);
    if (alpha < 0.001) discard;
    o = vec4(vTint.rgb, alpha * vTint.a);
  }`,

  /* AA line segment via distance-to-segment in fragment shader */
  lineVS: `#version 300 es
  precision highp float;
  layout(location=0) in vec4 aLine; /* x0,y0,x1,y1 per instance */
  uniform vec2 uViewport; uniform float uThickPx; uniform vec4 uTint;
  out vec2 vP; out vec2 vA; out vec2 vB; out float vR; out vec4 vTint;
  vec2 px2ndc(vec2 p){ return vec2( (p.x/uViewport.x)*2.0 - 1.0, 1.0 - (p.y/uViewport.y)*2.0 ); }
  void main(){
    vec2 a = aLine.xy, b = aLine.zw;
    float margin = 0.5*uThickPx + 2.0;
    vec2 minp = min(a,b) - vec2(margin);
    vec2 maxp = max(a,b) + vec2(margin);
    int v = gl_VertexID % 6;
    vec2 p = (v==0? vec2(minp.x,minp.y) :
              v==1? vec2(maxp.x,minp.y) :
              v==2? vec2(maxp.x,maxp.y) :
              v==3? vec2(minp.x,minp.y) :
              v==4? vec2(maxp.x,maxp.y) : vec2(minp.x,maxp.y));
    gl_Position = vec4(px2ndc(p), 0.0, 1.0);
    vP = p; vA = a; vB = b; vR = 0.5*uThickPx; vTint = uTint;
  }`,
  lineFS: `#version 300 es
  precision highp float;
  in vec2 vP; in vec2 vA; in vec2 vB; in float vR; in vec4 vTint; out vec4 o;
  void main(){
    vec2 ba = vB - vA;
    float h = clamp(dot(vP - vA, ba) / max(dot(ba,ba), 1e-6), 0.0, 1.0);
    vec2 nearp = vA + h * ba;
    float d = length(vP - nearp);
    float fw = fwidth(d);
    float alpha = 1.0 - smoothstep(vR - fw, vR + fw, d);
    if (alpha < 0.001) discard;
    o = vec4(vTint.rgb, alpha * vTint.a);
  }`,
};

function compileProgram(gl, vsSrc, fsSrc) {
  const vs = gl.createShader(gl.VERTEX_SHADER);
  gl.shaderSource(vs, vsSrc);
  gl.compileShader(vs);
  if (!gl.getShaderParameter(vs, gl.COMPILE_STATUS))
    throw new Error(gl.getShaderInfoLog(vs));

  const fs = gl.createShader(gl.FRAGMENT_SHADER);
  gl.shaderSource(fs, fsSrc);
  gl.compileShader(fs);
  if (!gl.getShaderParameter(fs, gl.COMPILE_STATUS))
    throw new Error(gl.getShaderInfoLog(fs));

  const prog = gl.createProgram();
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS))
    throw new Error(gl.getProgramInfoLog(prog));
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  return prog;
}

class GLPipelines {
  constructor(gl, fmtSRGB = true) {
    this.gl = gl;

    // Columns
    this.colsProg = compileProgram(gl, GLSL.colsVS, GLSL.colsFS);
    this.colsLoc = {
      uViewport: gl.getUniformLocation(this.colsProg, "uViewport"),
      uXOff: gl.getUniformLocation(this.colsProg, "uXOff"),
      uTint: gl.getUniformLocation(this.colsProg, "uTint"),
    };
    this.colsVAO = gl.createVertexArray();
    this.colsVBO = gl.createBuffer(); // per-instance (yMin,yMax)
    this.colsCapacity = 0;
    gl.bindVertexArray(this.colsVAO);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.colsVBO);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 1, gl.FLOAT, false, 8, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 1, gl.FLOAT, false, 8, 4);
    gl.vertexAttribDivisor(0, 1);
    gl.vertexAttribDivisor(1, 1);
    gl.bindVertexArray(null);

    // Rects
    this.rectProg = compileProgram(gl, GLSL.rectVS, GLSL.rectFS);
    this.rectLoc = {
      uViewport: gl.getUniformLocation(this.rectProg, "uViewport"),
      uTint: gl.getUniformLocation(this.rectProg, "uTint"),
    };
    this.rectVAO = gl.createVertexArray();
    this.rectVBO = gl.createBuffer();
    this.rectCapVerts = 0;
    gl.bindVertexArray(this.rectVAO);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.rectVBO);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 8, 0);
    gl.bindVertexArray(null);

    // Circles
    this.circleProg = compileProgram(gl, GLSL.circleVS, GLSL.circleFS);
    this.circleLoc = {
      uViewport: gl.getUniformLocation(this.circleProg, "uViewport"),
      uSampleSpacingPx: gl.getUniformLocation(
        this.circleProg,
        "uSampleSpacingPx",
      ),
      uTint: gl.getUniformLocation(this.circleProg, "uTint"),
    };
    this.circleVAO = gl.createVertexArray();
    this.circleVBO = gl.createBuffer(); // per-instance (cx,cy)
    this.circleCapacity = 0;
    gl.bindVertexArray(this.circleVAO);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.circleVBO);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 1, gl.FLOAT, false, 8, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 1, gl.FLOAT, false, 8, 4);
    gl.vertexAttribDivisor(0, 1);
    gl.vertexAttribDivisor(1, 1);
    gl.bindVertexArray(null);

    // Lines
    this.lineProg = compileProgram(gl, GLSL.lineVS, GLSL.lineFS);
    this.lineLoc = {
      uViewport: gl.getUniformLocation(this.lineProg, "uViewport"),
      uThickPx: gl.getUniformLocation(this.lineProg, "uThickPx"),
      uTint: gl.getUniformLocation(this.lineProg, "uTint"),
    };
    this.lineVAO = gl.createVertexArray();
    this.lineVBO = gl.createBuffer(); // per-instance (x0,y0,x1,y1)
    this.lineCapacity = 0;
    gl.bindVertexArray(this.lineVAO);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.lineVBO);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 16, 0);
    gl.vertexAttribDivisor(0, 1);
    gl.bindVertexArray(null);
  }

  ensureBufferCapacity(buf, capBytes, needBytes) {
    const gl = this.gl;
    if (needBytes <= capBytes) return capBytes;
    let newBytes = 1;
    while (newBytes < needBytes) newBytes <<= 1;
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, newBytes, gl.DYNAMIC_DRAW);
    return newBytes;
  }

  orphan(target, bytes) {
    // Orphan the buffer to give the driver fresh storage and avoid stalls
    this.gl.bufferData(target, bytes, this.gl.STREAM_DRAW);
  }

  render({
    width,
    height,
    channelSpans,
    channelTints,
    rects,
    dots,
    dotColor,
    sampleSpacingPx,
    lines,
    lineColor,
    lineThicknessPx,
    columnsAlpha,
  }) {
    const gl = this.gl;
    gl.viewport(0, 0, width, height);
    gl.enable(gl.BLEND);
    gl.blendFuncSeparate(
      gl.SRC_ALPHA,
      gl.ONE_MINUS_SRC_ALPHA,
      gl.ONE,
      gl.ONE_MINUS_SRC_ALPHA,
    );
    gl.clearColor(44 / 255, 51 / 255, 59 / 255, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT);

    const vp = [width, height];

    /* Merge and upload columns */
    let totalInstances = 0;
    for (const spans of channelSpans) totalInstances += (spans.length / 2) | 0;

    if (totalInstances > 0) {
      gl.useProgram(this.colsProg);
      gl.uniform2f(this.colsLoc.uViewport, vp[0], vp[1]);
      gl.uniform1f(this.colsLoc.uXOff, 0.0);

      const needBytes = totalInstances * 2 * 4; // yMin,yMax floats
      this.colsCapacity = this.ensureBufferCapacity(
        this.colsVBO,
        this.colsCapacity,
        needBytes,
      );

      // Upload merged
      let off = 0;
      gl.bindBuffer(gl.ARRAY_BUFFER, this.colsVBO);
      this.orphan(gl.ARRAY_BUFFER, this.colsCapacity);
      gl.bufferSubData(
        gl.ARRAY_BUFFER,
        0,
        (() => {
          const merged = new Float32Array(totalInstances * 2);
          let o = 0;
          for (const spans of channelSpans) {
            merged.set(spans, o);
            o += spans.length;
          }
          return merged;
        })(),
      );

      gl.bindVertexArray(this.colsVAO);
      let base = 0;
      for (let ci = 0; ci < channelSpans.length; ci++) {
        const spans = channelSpans[ci];
        const count = (spans.length / 2) | 0;
        if (count <= 0) continue;

        const tint =
          ci < channelTints.length
            ? channelTints[ci].slice()
            : WAVE_PRIMARY.slice();
        tint[3] = columnsAlpha;

        gl.uniform4f(this.colsLoc.uTint, tint[0], tint[1], tint[2], tint[3]);
        // Use blending only if alpha < 1
        if (columnsAlpha >= 0.9999) gl.disable(gl.BLEND);
        else gl.enable(gl.BLEND);

        const strideBytes = 8;
        const byteOff = base * strideBytes;
        gl.bindBuffer(gl.ARRAY_BUFFER, this.colsVBO);
        gl.vertexAttribPointer(0, 1, gl.FLOAT, false, 8, byteOff + 0);
        gl.vertexAttribPointer(1, 1, gl.FLOAT, false, 8, byteOff + 4);
        gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, count);
        base += count;
      }
      gl.bindVertexArray(null);
    }

    /* Lines (polyline overlay) */
    if (lines.length > 0) {
      gl.useProgram(this.lineProg);
      gl.uniform2f(this.lineLoc.uViewport, vp[0], vp[1]);
      gl.uniform1f(this.lineLoc.uThickPx, lineThicknessPx);
      gl.uniform4f(
        this.lineLoc.uTint,
        lineColor[0],
        lineColor[1],
        lineColor[2],
        lineColor[3],
      );

      const instances = (lines.length / 4) | 0; // 4 floats per segment
      const needBytes = lines.length * 4; // bytes to upload = floatCount * 4
      this.lineCapacity = this.ensureBufferCapacity(
        this.lineVBO,
        this.lineCapacity,
        needBytes,
      );

      gl.bindBuffer(gl.ARRAY_BUFFER, this.lineVBO);
      this.orphan(gl.ARRAY_BUFFER, this.lineCapacity);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, new Float32Array(lines));

      gl.bindVertexArray(this.lineVAO);
      gl.enable(gl.BLEND);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, instances); // <-- use segment count
      gl.bindVertexArray(null);
    }

    /* Sample dots */
    if (dots.length > 0) {
      gl.useProgram(this.circleProg);
      gl.uniform2f(this.circleLoc.uViewport, vp[0], vp[1]);
      gl.uniform1f(this.circleLoc.uSampleSpacingPx, sampleSpacingPx);
      gl.uniform4f(
        this.circleLoc.uTint,
        dotColor[0],
        dotColor[1],
        dotColor[2],
        dotColor[3],
      );

      const instances = (dots.length / 2) | 0;
      const needBytes = dots.length * 4;
      this.circleCapacity = this.ensureBufferCapacity(
        this.circleVBO,
        this.circleCapacity,
        needBytes,
      );
      gl.bindBuffer(gl.ARRAY_BUFFER, this.circleVBO);
      this.orphan(gl.ARRAY_BUFFER, this.circleCapacity);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, new Float32Array(dots));

      gl.bindVertexArray(this.circleVAO);
      gl.enable(gl.BLEND);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, instances);
      gl.bindVertexArray(null);
    }

    /* Rect overlays (unused in this port, but kept for parity) */
    if (rects.length > 0) {
      gl.useProgram(this.rectProg);
      gl.uniform2f(this.rectLoc.uViewport, vp[0], vp[1]);
      gl.bindVertexArray(this.rectVAO);
      for (const r of rects) {
        const [p0, p1, rgba] = r;
        const verts = new Float32Array([
          p0[0],
          p0[1],
          p1[0],
          p0[1],
          p1[0],
          p1[1],
          p0[0],
          p0[1],
          p1[0],
          p1[1],
          p0[0],
          p1[1],
        ]);
        const needBytes = verts.length * 4;
        this.rectCapVerts = this.ensureBufferCapacity(
          this.rectVBO,
          this.rectCapVerts,
          needBytes,
        );
        gl.bindBuffer(gl.ARRAY_BUFFER, this.rectVBO);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, verts);
        gl.uniform4f(this.rectLoc.uTint, rgba[0], rgba[1], rgba[2], rgba[3]);
        gl.enable(gl.BLEND);
        gl.drawArrays(gl.TRIANGLES, 0, 6);
      }
      gl.bindVertexArray(null);
    }
  }

  /* Render multiple independent column batches with their own X offsets
     (used to place clips at the correct timeline positions). */
  renderColumnBatches(batches, width, height) {
    const gl = this.gl;
    gl.viewport(0, 0, width, height);
    gl.enable(gl.BLEND);
    gl.blendFuncSeparate(
      gl.SRC_ALPHA,
      gl.ONE_MINUS_SRC_ALPHA,
      gl.ONE,
      gl.ONE_MINUS_SRC_ALPHA,
    );
    gl.clearColor(44 / 255, 51 / 255, 59 / 255, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT);

    gl.useProgram(this.colsProg);
    gl.uniform2f(this.colsLoc.uViewport, width, height);
    gl.bindVertexArray(this.colsVAO);

    for (const b of batches) {
      const spans = b.spans;
      if (!spans || spans.length === 0) continue;
      const needBytes = spans.length * 4;
      this.colsCapacity = this.ensureBufferCapacity(
        this.colsVBO,
        this.colsCapacity,
        needBytes,
      );
      gl.bindBuffer(gl.ARRAY_BUFFER, this.colsVBO);
      this.orphan(gl.ARRAY_BUFFER, this.colsCapacity);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, spans);
      const tint = b.tint || WAVE_PRIMARY;
      gl.uniform4f(
        this.colsLoc.uTint,
        tint[0],
        tint[1],
        tint[2],
        tint[3] ?? 1.0,
      );
      gl.uniform1f(this.colsLoc.uXOff, b.xOffsetPx || 0.0);
      const count = (spans.length / 2) | 0;
      gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, count);
    }
    gl.bindVertexArray(null);
  }
}

/* ------------------------------- SoundWidget ------------------------------- */

class InputState {
  constructor() {
    this.mouse_x = 0;
    this.mouse_y = 0;
    this.last_mouse_x = 0;
    this.last_mouse_y = 0;
    this.mouse_vel_x = 0.0;
    this.mouse_vel_z_steps = 0;
    this.lmb = false;
    this.lmb_clicked = false;
    this.lmb_unclicked = false;
    this.mmb = false;
    this.mmb_unclicked = false;
    this.rmb = false;
    this.wheel_pan_x = 0.0;
    this.keysDown = new Set();
    this.keysPressed = new Set();
    this.mods = { meta: false, shift: false };
  }
  beginFrame() {
    this.mouse_vel_x = 0;
    this.mouse_vel_z_steps = 0;
    this.wheel_pan_x = 0;
    this.lmb_clicked = false;
    this.lmb_unclicked = false;
    this.mmb_unclicked = false;
    this.keysPressed.clear();
  }
  endFrame() {
    this.last_mouse_x = this.mouse_x;
    this.last_mouse_y = this.mouse_y;
  }
  onCursor(x, y) {
    this.mouse_x = Math.round(x);
    this.mouse_y = Math.round(y);
    this.mouse_vel_x = this.mouse_x - this.last_mouse_x;
  }
  onMouseInput(btn, pressed) {
    if (btn === 0) {
      if (pressed && !this.lmb) this.lmb_clicked = true;
      if (!pressed && this.lmb) this.lmb_unclicked = true;
      this.lmb = pressed;
    }
    if (btn === 1) {
      if (!pressed && this.mmb) this.mmb_unclicked = true;
      this.mmb = pressed;
    }
    if (btn === 2) {
      this.rmb = pressed;
    }
  }
  onWheel(dx, dy, deltaMode, metaKey) {
    const cmd = !!metaKey;
    if (deltaMode === 1) {
      // line
      if (cmd) {
        if (dy > 0) this.mouse_vel_z_steps++;
        else if (dy < 0) this.mouse_vel_z_steps--;
      } else this.wheel_pan_x += (dx + dy) * 40.0;
    } else {
      // pixel
      if (cmd) {
        if (dy > 0) this.mouse_vel_z_steps++;
        else if (dy < 0) this.mouse_vel_z_steps--;
      } else this.wheel_pan_x += dx + dy;
    }
  }
  onKey(code, pressed) {
    if (pressed) {
      if (!this.keysDown.has(code)) this.keysPressed.add(code);
      this.keysDown.add(code);
    } else this.keysDown.delete(code);
  }
  key(code) {
    return this.keysDown.has(code);
  }
  keyDown(code) {
    return this.keysPressed.has(code);
  }
}

class SoundWidget {
  constructor() {
    this.width = 20;
    this.height = 20;
    this.left = 0;
    this.top = 0;
    this.target_hzoom_ratio = -1.0;
    this.target_hoffset = 0.0;
    this.h_offset = 0.0;
    this.h_zoom_ratio = -1.0;
    this.display_mins = new Int16Array(0);
    this.display_maxes = new Int16Array(0);
    this.show_sample_dots = true;
    this.sound = null;
    this.can_sleep_hint = false;
    this.display_style = DisplayStyle.Split;
    this.timeline = null; // when set, pan/zoom operates over the DAW timeline
  }
  static MIN_SPP = 1.0 / 4096.0;
  static DOTS_MIN_SPACING_PX = 0.75;

  isAnimating(input) {
    const EPS = 0.0008;
    return (
      input.mmb ||
      input.rmb ||
      Math.abs(this.h_zoom_ratio - this.target_hzoom_ratio) > EPS ||
      Math.abs(this.h_offset - this.target_hoffset) > EPS ||
      Math.abs(input.mouse_vel_x) > EPS
    );
  }
  setRect(x, y, w, h) {
    this.left = x | 0;
    this.top = y | 0;
    if (w !== this.width || h !== this.height) {
      this.width = w | 0;
      this.height = h | 0;
      this.display_mins = new Int16Array(Math.max(1, this.width));
      this.display_maxes = new Int16Array(Math.max(1, this.width));
    }
  }
  async openAudioBuffer(abuf, nameHint = "audio") {
    const s = await Sound.fromAudioBuffer(abuf, nameHint);
    this.sound = s;
    this.h_offset = 0;
    this.target_hoffset = 0;
    this.h_zoom_ratio = -1;
    this.target_hzoom_ratio = -1;
  }
  openSynthetic() {
    const sr = 44100,
      seconds = 2,
      frames = (seconds * sr) | 0;
    const nch = 2;
    const sound = Sound.newEmpty();
    sound.num_channels = 2;
    sound.sample_rate = sr;
    sound.channels = [new SoundChannel(), new SoundChannel()];
    for (let ch = 0; ch < 2; ch++) {
      let written = 0;
      while (written < frames) {
        const b = new SampleBlock();
        let i = 0;
        while (i < SampleBlock.MAX_SAMPLES && written + i < frames) {
          const t = (written + i) / sr;
          const freq = ch === 0 ? 440 : 660;
          const val = Math.sin(t * 2 * Math.PI * freq) * 0.6;
          b.setSample(i, (val * SAMPLE_MAX_V) | 0);
          i++;
        }
        b.len = i;
        b.recalcLuts();
        sound.channels[ch].blocks.push(b);
        written += i;
      }
      sound.channels[ch].total_len = written;
    }
    this.sound = sound;
    this.h_offset = 0;
    this.target_hoffset = 0;
    this.h_zoom_ratio = -1;
    this.target_hzoom_ratio = -1;
  }
  nearlyEqual(a, b) {
    return Math.abs(a - b) < 1e-5;
  }
  isMouseInBounds(input) {
    const x = input.mouse_x,
      y = input.mouse_y;
    return (
      x >= this.left &&
      x < this.left + this.width &&
      y >= this.top &&
      y < this.top + this.height
    );
  }
  applyPhaseLockedZoom(spp_new, anchor_px, total_len) {
    const spp_old = Math.max(this.h_zoom_ratio, SoundWidget.MIN_SPP);
    const first_center_old = Math.round(this.h_offset / spp_old) * spp_old;
    const k = Math.floor(clamp(anchor_px, 0, this.width - 1));
    const s_anchor_center = first_center_old + k * spp_old;

    const max_spp = Math.max(
      SoundWidget.MIN_SPP,
      total_len / Math.max(1, this.width),
    );
    spp_new = clamp(spp_new, SoundWidget.MIN_SPP, max_spp);
    let first_center_new = s_anchor_center - k * spp_new;
    const max_left = Math.max(0, total_len - this.width * spp_new);
    first_center_new = clamp(first_center_new, 0, max_left);

    this.target_hzoom_ratio = spp_new;
    this.h_zoom_ratio = spp_new;
    this.target_hoffset = first_center_new;
    this.h_offset = first_center_new;
    this.can_sleep_hint = false;
  }
  async advance(input, dt) {
    const total_len = this.timeline
      ? Math.ceil(
          (this.timeline.totalBeats || 0) *
            (this.timeline.sampleRate /
              Math.max(0.0001, this.timeline.bps || 2)),
        )
      : (this.sound?.channels?.[0]?.getLength?.() ?? 44100 * 10);

    if (this.h_zoom_ratio < 0) {
      this.h_zoom_ratio = total_len / Math.max(1, this.width);
      this.target_hzoom_ratio = this.h_zoom_ratio;
    }

    if (this.can_sleep_hint) dt = Math.min(dt, 0.01);
    this.can_sleep_hint = true;

    // Wheel zoom
    const ZI = 1.3;
    if (input.mouse_vel_z_steps !== 0) {
      let spp_new = this.h_zoom_ratio;
      const steps = Math.abs(input.mouse_vel_z_steps) | 0;
      if (input.mouse_vel_z_steps > 0)
        for (let i = 0; i < steps; i++) spp_new /= ZI;
      else for (let i = 0; i < steps; i++) spp_new *= ZI;
      const anchor_px = this.isMouseInBounds(input)
        ? input.mouse_x - this.left
        : 0.5 * this.width;
      this.applyPhaseLockedZoom(spp_new, anchor_px, total_len);
    }

    // Trackpad pan
    if (Math.abs(input.wheel_pan_x) > 0) {
      this.target_hoffset -= input.wheel_pan_x * this.h_zoom_ratio;
      this.can_sleep_hint = false;
    }
    // MMB/RMB drag pan
    if (input.mmb || input.rmb) {
      this.h_offset -= input.mouse_vel_x * this.h_zoom_ratio;
      this.target_hoffset =
        this.h_offset - input.mouse_vel_x * this.h_zoom_ratio;
      this.can_sleep_hint = false;
    } else if (input.mmb_unclicked) {
      this.target_hoffset -= input.mouse_vel_x * this.h_zoom_ratio * 50.0;
    }

    // Keyboard zoom
    const key_anchor_px = 0.5 * this.width;
    const kstep = 1.0 + 1.3 * dt;
    if (input.key("ArrowUp"))
      this.applyPhaseLockedZoom(
        this.h_zoom_ratio / kstep,
        key_anchor_px,
        total_len,
      );
    if (input.key("ArrowDown"))
      this.applyPhaseLockedZoom(
        this.h_zoom_ratio * kstep,
        key_anchor_px,
        total_len,
      );
    if (input.keyDown("PageUp"))
      this.applyPhaseLockedZoom(
        this.h_zoom_ratio / (kstep * 8.0),
        key_anchor_px,
        total_len,
      );
    if (input.keyDown("PageDown"))
      this.applyPhaseLockedZoom(
        this.h_zoom_ratio * (kstep * 8.0),
        key_anchor_px,
        total_len,
      );

    const key_h_scroll_impulse = 1000.0 * this.h_zoom_ratio * dt;
    if (input.key("ArrowLeft")) {
      this.target_hoffset -= key_h_scroll_impulse;
      this.can_sleep_hint = false;
    }
    if (input.key("ArrowRight")) {
      this.target_hoffset += key_h_scroll_impulse;
      this.can_sleep_hint = false;
    }

    if (input.keyDown("Home")) {
      this.target_hoffset = 0;
      this.can_sleep_hint = false;
    } else if (input.keyDown("End")) {
      const samples_on_screen = this.width * this.h_zoom_ratio;
      this.target_hoffset = total_len - samples_on_screen;
      this.can_sleep_hint = false;
    }
    if (input.keyDown("KeyD")) {
      this.show_sample_dots = !this.show_sample_dots;
      this.can_sleep_hint = false;
    }

    // Clamp zoom target
    const max_spp = Math.max(
      SoundWidget.MIN_SPP,
      total_len / Math.max(1, this.width),
    );
    this.target_hzoom_ratio = clamp(
      this.target_hzoom_ratio,
      SoundWidget.MIN_SPP,
      max_spp,
    );

    // Smoothing
    const zoom_blend = dt * 18.0;
    this.h_zoom_ratio =
      (1.0 - zoom_blend) * this.h_zoom_ratio +
      zoom_blend * this.target_hzoom_ratio;

    const f1 = 10.0 * dt,
      f2 = 1.0 - f1;
    this.h_offset = f2 * this.h_offset + f1 * this.target_hoffset;

    // enforce constraints
    let max_hoffset = total_len - this.width * this.h_zoom_ratio;
    if (max_hoffset < 0) max_hoffset = 0;
    this.h_offset = clamp(this.h_offset, 0, max_hoffset);
    this.target_hoffset = clamp(this.target_hoffset, 0, max_hoffset);
    if (this.h_zoom_ratio < SoundWidget.MIN_SPP)
      this.h_zoom_ratio = SoundWidget.MIN_SPP;

    if (
      !this.nearlyEqual(this.h_zoom_ratio, this.target_hzoom_ratio) ||
      !this.nearlyEqual(this.h_offset, this.target_hoffset)
    ) {
      this.can_sleep_hint = false;
    }
  }

  cycleDisplayStyle(reverse = false) {
    this.display_style =
      (this.display_style === DisplayStyle.Split) ^ !reverse
        ? DisplayStyle.Mono
        : DisplayStyle.Split;
    this.can_sleep_hint = false;
  }

  channelTint(chIdx, nch, alpha) {
    let c =
      nch <= 1
        ? WAVE_PRIMARY.slice()
        : lightenRGBA(WAVE_PRIMARY, (chIdx / (nch - 1)) * 0.6);
    c[3] = alpha;
    return c;
  }

  buildLanes(sound) {
    const height = Math.max(1, this.height);
    const lanes = [];
    if (this.display_style === DisplayStyle.Split) {
      const nch = Math.max(1, sound.num_channels) | 0;
      const v_zoom_ratio = height / (65536.0 * nch);
      const ch_h = Math.floor(this.height / nch);
      for (let ci = 0; ci < nch; ci++) {
        const ch = sound.channels[ci];
        const y_mid = this.top + ch_h * ci + Math.floor(ch_h / 2);
        lanes.push([Lane.Channel(ch), y_mid, v_zoom_ratio]);
      }
    } else {
      const v_zoom_ratio = height / 65536.0;
      const y_mid = this.top + height * 0.5;
      lanes.push([Lane.MonoMix(sound.channels), y_mid, v_zoom_ratio]);
    }
    return lanes;
  }
}

/* ----------------------------------- App ----------------------------------- */

class App {
  constructor(gl, canvas, actx) {
    this.canvas = canvas;
    this.gl = gl;
    this.pipes = new GLPipelines(gl);
    this.widget = new SoundWidget();
    this.assetBank = new AssetBank(actx, () => this.requestFrame());
    this.input = new InputState();
    this.lastTime = performance.now();
    this.runningRAF = null;
    this.columnsAlpha = 1;
    this.detailMode = "columns"; // 'columns' | 'curve' - mutually exclusive modes
    this.smooth = 0; // 0..1 (from slider)
    this.envelope = { psC: new Float32Array(0), psR: new Float32Array(0) }; // prefix sums scratch
    this.timeline = null;
    this.dpr = 1;
  }

  ensureEnvelopeScratch(n) {
    // need n+1 prefix entries
    if (this.envelope.psC.length < n + 1) {
      this.envelope.psC = new Float32Array(n + 1);
      this.envelope.psR = new Float32Array(n + 1);
    }
  }

  // Map 0..1 slider to a pixel radius.
  // Quadratic response gives more control at the low end.
  computeSmoothRadiusPx() {
    if (this.smooth <= 0) return 0;
    const maxR = Math.floor(Math.min(96, this.widget.width * 0.05)); // ≤5% of width, cap 96px
    return Math.max(1, Math.floor(this.smooth * this.smooth * maxR));
  }

  resize() {
    // Keep drawingBuffer in device pixels to avoid resampling shimmer
    const dpr = Math.max(1, window.devicePixelRatio || 1);
    const w = Math.floor(this.canvas.clientWidth * dpr);
    const h = Math.floor(this.canvas.clientHeight * dpr);
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
      this.dpr = this.canvas.clientWidth > 0 ? w / this.canvas.clientWidth : 1;
      this.gl.viewport(0, 0, w, h);
      this.widget.setRect(0, 0, w, h);
    }
  }
  cssToDevice(px) {
    return Math.round(px * this.dpr);
  }

  setTimelineFromProject(project) {
    const sr = this.widget.sound?.sample_rate || 44100;
    this.timeline = new DawTimeline(project, sr);
    this.widget.timeline = this.timeline;
  }
  requestFrame() {
    if (this.runningRAF) return;
    const loop = async (t) => {
      this.runningRAF = null;
      this.resize();
      const dt = Math.min(0.05, (t - this.lastTime) / 1000);
      this.lastTime = t;

      // Keep widget aware of the active timeline (if any)
      this.widget.timeline = this.timeline;
      await this.widget.advance(this.input, dt);

      const channelSpans = [];
      const channelTints = [];
      const rects = [];

      let dots = [];
      let lines = [];

      let sampleSpacing = 1.0;

      const sound = this.widget.sound;
      if (this.timeline) {
        // ---- DAW Timeline render path (columns-only; uses existing LUT renderer) ----
        const tl = this.timeline;
        const sPB = tl.sampleRate / Math.max(0.0001, tl.bps || 2); // "timeline samples" per beat
        const tspp = this.widget.h_zoom_ratio; // timeline samples per pixel
        const leftTS = this.widget.h_offset;
        const rightTS = leftTS + this.widget.width * tspp;
        const leftBeat = leftTS / sPB,
          rightBeat = rightTS / sPB;

        // Per-clip decision with smooth grow-in transition
        const BLEND_START_SRC = 0.15;
        const BLEND_END_SRC = 2.25;

        const batches = [];
        const detailRenders = []; // Store individual clip renders for different colors
        let yCursor = 0;
        let anyDetails = false;
        for (const tr of tl.tracks) {
          const thCss = Math.max(20, tr.height || 88);
          const th = this.cssToDevice(thCss);
          const yMid = yCursor + Math.floor(th / 2);
          const v_zoom_ratio = th / 65536.0; // match existing vertical mapping
          const tint = hexToRGBA(tr.color || "#3498db", 1.0);

          for (const clip of tr.clips) {
            const cStart = clip.startBeats,
              cEnd = clip.endBeats;
            if (cEnd <= cStart) continue;
            if (cEnd < leftBeat || cStart > rightBeat) continue; // not visible

            const visB0 = Math.max(cStart, leftBeat);
            const visB1 = Math.min(cEnd, rightBeat);
            const visTS0 = visB0 * sPB;
            const visTS1 = visB1 * sPB;
            const px0 = Math.floor((visTS0 - leftTS) / tspp);
            const px1 = Math.ceil((visTS1 - leftTS) / tspp);
            const wClip = Math.max(0, px1 - px0);
            if (wClip <= 0) continue;

            // Constant-tempo fast path: sourceStart = timelineSample + K
            const readStartSamples = clip.readStartBeats * sPB;
            const shiftK = readStartSamples - clip.startBeats * sPB;
            const sourceStartF_timeline = leftTS + px0 * tspp + shiftK;

            const mins = new Int16Array(wClip);
            const maxs = new Int16Array(wClip);

            // Use each clip's own audio via the AssetBank, fallback to main sound
            let clipSound = this.assetBank.getClipSound(clip);
            if (!clipSound) clipSound = sound; // fallback to main loaded sound
            if (!clipSound) continue; // still no audio available
            const ch = clipSound?.channels?.[0];
            if (!ch) continue;
            // Scale timeline sample-space to the clip's source sample-space
            const scale =
              clipSound.sample_rate && tl.sampleRate
                ? clipSound.sample_rate / tl.sampleRate
                : 1.0;
            const sourceStartF = sourceStartF_timeline * scale;
            const tspp_src = tspp * scale;
            const sdx_src = 1.0 / Math.max(tspp_src, 1e-9); // pixels per SOURCE sample

            await ch.prefetch_for_display(sourceStartF, wClip, tspp_src);
            ch.calc_display_data(sourceStartF, mins, maxs, wClip, tspp_src);

            const t = smoothstep(BLEND_START_SRC, BLEND_END_SRC, sdx_src);
            // Optionally smooth the per-pixel envelope for the timeline clip
            let minsForSpans = mins,
              maxsForSpans = maxs;
            if (this.smooth > 0) {
              const rPx = this.computeSmoothRadiusPx(); // pixels
              this.ensureEnvelopeScratch(wClip); // prefix sums size n+1
              const sMins = new Int16Array(wClip);
              const sMaxs = new Int16Array(wClip);
              smoothEnvelopeBox(
                mins,
                maxs,
                sMins,
                sMaxs,
                rPx,
                this.envelope.psC,
                this.envelope.psR,
              );
              minsForSpans = sMins;
              maxsForSpans = sMaxs;
            }

            // Always build columns, but fade by (1 - t).
            // If smoothing is on, don't force a minimum thickness.
            const minThickTL = this.smooth <= 0 ? 1.5 : 0;
            const spans = spansFromExtents(
              yMid,
              v_zoom_ratio,
              wClip,
              this.widget.height,
              minsForSpans,
              maxsForSpans,
              minThickTL,
            );
            const tintCol = tint.slice();
            tintCol[3] = 1.0 - t;
            batches.push({
              spans,
              xOffsetPx: this.widget.left + px0,
              tint: tintCol,
            });

            // Build (decimated) curve when t>0
            if (t > 0) {
              anyDetails = true;
              const sampleStep = Math.max(
                1,
                Math.floor(1.0 / Math.max(sdx_src, 1e-6)),
              );
              const effDx = sdx_src * sampleStep;
              const clipTotalLen = ch.getLength();
              if (clipTotalLen > 0) {
                const s0 = Math.max(0, Math.floor(sourceStartF));
                const s1 = Math.min(
                  clipTotalLen,
                  Math.ceil(sourceStartF + wClip * tspp_src) + 1,
                );
                const clipDots = [];
                const clipLines = [];
                const clipLane = Lane.Channel(ch);
                buildLaneDotsAndCurve(
                  clipLane,
                  this.widget.left + px0,
                  wClip,
                  sourceStartF,
                  tspp_src,
                  s0,
                  s1,
                  yMid,
                  v_zoom_ratio,
                  effDx,
                  clipDots,
                  clipLines,
                  sampleStep,
                );
                detailRenders.push({
                  dots: clipDots,
                  lines: clipLines,
                  color: [tint[0], tint[1], tint[2], t], // fade IN by t
                  sampleSpacing: effDx,
                });
              }
            }
          }

          yCursor += th;
        }

        // Render columns first (clears the buffer), then overlay details
        if (batches.length > 0) {
          this.pipes.renderColumnBatches(
            batches,
            this.canvas.width,
            this.canvas.height,
          );
        }
        if (detailRenders.length > 0) {
          if (batches.length === 0) {
            // clear once if we didn't draw columns
            const gl = this.gl;
            gl.viewport(0, 0, this.canvas.width, this.canvas.height);
            gl.enable(gl.BLEND);
            gl.blendFuncSeparate(
              gl.SRC_ALPHA,
              gl.ONE_MINUS_SRC_ALPHA,
              gl.ONE,
              gl.ONE_MINUS_SRC_ALPHA,
            );
            gl.clearColor(44 / 255, 51 / 255, 59 / 255, 1.0);
            gl.clear(gl.COLOR_BUFFER_BIT);
          }
          for (const render of detailRenders) {
            const lineThickness = clamp(render.sampleSpacing * 0.18, 1.0, 2.6);
            // lines
            if (render.lines.length > 0) {
              const gl = this.gl;
              gl.useProgram(this.pipes.lineProg);
              gl.uniform2f(
                this.pipes.lineLoc.uViewport,
                this.canvas.width,
                this.canvas.height,
              );
              gl.uniform1f(this.pipes.lineLoc.uThickPx, lineThickness);
              gl.uniform4f(
                this.pipes.lineLoc.uTint,
                render.color[0],
                render.color[1],
                render.color[2],
                render.color[3],
              );
              const instances = (render.lines.length / 4) | 0;
              const needBytes = render.lines.length * 4;
              this.pipes.lineCapacity = this.pipes.ensureBufferCapacity(
                this.pipes.lineVBO,
                this.pipes.lineCapacity,
                needBytes,
              );
              gl.bindBuffer(gl.ARRAY_BUFFER, this.pipes.lineVBO);
              this.pipes.orphan(gl.ARRAY_BUFFER, this.pipes.lineCapacity);
              gl.bufferSubData(
                gl.ARRAY_BUFFER,
                0,
                new Float32Array(render.lines),
              );
              gl.bindVertexArray(this.pipes.lineVAO);
              gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, instances);
              gl.bindVertexArray(null);
            }
            // dots (optional)
            if (this.widget.show_sample_dots && render.dots.length > 0) {
              const gl = this.gl;
              gl.useProgram(this.pipes.circleProg);
              gl.uniform2f(
                this.pipes.circleLoc.uViewport,
                this.canvas.width,
                this.canvas.height,
              );
              gl.uniform1f(
                this.pipes.circleLoc.uSampleSpacingPx,
                render.sampleSpacing,
              );
              gl.uniform4f(
                this.pipes.circleLoc.uTint,
                render.color[0],
                render.color[1],
                render.color[2],
                render.color[3],
              );
              const instances = (render.dots.length / 2) | 0;
              const needBytes = render.dots.length * 4;
              this.pipes.circleCapacity = this.pipes.ensureBufferCapacity(
                this.pipes.circleVBO,
                this.pipes.circleCapacity,
                needBytes,
              );
              gl.bindBuffer(gl.ARRAY_BUFFER, this.pipes.circleVBO);
              this.pipes.orphan(gl.ARRAY_BUFFER, this.pipes.circleCapacity);
              gl.bufferSubData(
                gl.ARRAY_BUFFER,
                0,
                new Float32Array(render.dots),
              );
              gl.bindVertexArray(this.pipes.circleVAO);
              gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, instances);
              gl.bindVertexArray(null);
            }
          }
        }
      } else if (sound) {
        const width = Math.max(1, this.widget.width) | 0;
        const lanes = this.widget.buildLanes(sound);

        const display_mins = new Int16Array(width);
        const display_maxes = new Int16Array(width);
        const scratch_mins = new Int16Array(width);
        const scratch_maxes = new Int16Array(width);

        // Prefetch everything needed for the visible window (once per lane)
        for (const [lane] of lanes) {
          if (lane.kind === "Channel") {
            await lane.payload.prefetch_for_display(
              this.widget.h_offset,
              width,
              this.widget.h_zoom_ratio,
            );
          } else {
            for (const ch of lane.payload) {
              await ch.prefetch_for_display(
                this.widget.h_offset,
                width,
                this.widget.h_zoom_ratio,
              );
            }
          }
        }

        // before the lanes loop, ensure scratch size once
        this.ensureEnvelopeScratch(width);

        for (let li = 0; li < lanes.length; li++) {
          const [lane, y_mid, v_zoom_ratio] = lanes[li];

          lane.fillPixelExtents(
            this.widget.h_offset,
            width,
            this.widget.h_zoom_ratio,
            display_mins,
            display_maxes,
            scratch_mins,
            scratch_maxes,
          );

          // Choose which arrays feed the spans
          let minsForSpans = scratch_mins;
          let maxsForSpans = scratch_maxes;

          // Apply smoothing ONLY for the zoomed-out envelope (columns mode)
          if (this.detailMode === "columns" && this.smooth > 0) {
            const rPx = this.computeSmoothRadiusPx();
            smoothEnvelopeBox(
              scratch_mins,
              scratch_maxes,
              display_mins,
              display_maxes,
              rPx,
              this.envelope.psC,
              this.envelope.psR,
            );
            minsForSpans = display_mins;
            maxsForSpans = display_maxes;
          }

          const spans = spansFromExtents(
            y_mid,
            v_zoom_ratio,
            width,
            this.widget.height,
            minsForSpans,
            maxsForSpans,
          );

          channelSpans.push(spans);
          channelTints.push(this.widget.channelTint(li, lanes.length, 1.0));
        }

        // Pixels-per-sample
        const sdx = 1.0 / this.widget.h_zoom_ratio;

        // Start showing the curve much earlier, reach full curve by ~2.25 px/sample
        const BLEND_START = 0.15; // much earlier than before
        const BLEND_END = 2.25;

        const detailT = smoothstep(BLEND_START, BLEND_END, sdx); // 0..1
        this.columnsAlpha = 1.0 - detailT;

        // Build curve only if there's any contribution
        let lineThickness = lerp(1.0, 2.6, detailT);
        let lineColor = [
          WAVE_PRIMARY[0],
          WAVE_PRIMARY[1],
          WAVE_PRIMARY[2],
          detailT,
        ];

        dots = [];
        lines = [];

        if (detailT > 0.0) {
          // When zoomed out, decimate samples so we don't explode work:
          // choose ~≤1 point per pixel
          const sampleStep = Math.max(1, Math.floor(1.0 / Math.max(sdx, 1e-6)));

          // Effective spacing between *drawn* samples (after decimation)
          const effSampleDxPx = sdx * sampleStep;

          if (
            this.widget.show_sample_dots &&
            effSampleDxPx >= SoundWidget.DOTS_MIN_SPACING_PX
          ) {
            const total_len = sound.channels[0].getLength();
            if (total_len > 0) {
              const s0 = Math.max(0, Math.floor(this.widget.h_offset));
              const s1 = Math.min(
                total_len,
                Math.ceil(
                  this.widget.h_offset +
                    this.widget.width * this.widget.h_zoom_ratio,
                ) + 1,
              );

              for (const [lane, y_mid, v_zoom_ratio] of lanes) {
                buildLaneDotsAndCurve(
                  lane,
                  this.widget.left,
                  this.widget.width,
                  this.widget.h_offset,
                  this.widget.h_zoom_ratio,
                  s0,
                  s1,
                  y_mid,
                  v_zoom_ratio,
                  effSampleDxPx,
                  dots,
                  lines,
                  sampleStep, // <— NEW ARG
                );
              }
            }
          } else {
            // No dots, but still render the line (using the same geometry)
            const total_len = sound.channels[0].getLength();
            if (total_len > 0) {
              const s0 = Math.max(0, Math.floor(this.widget.h_offset));
              const s1 = Math.min(
                total_len,
                Math.ceil(
                  this.widget.h_offset +
                    this.widget.width * this.widget.h_zoom_ratio,
                ) + 1,
              );
              for (const [lane, y_mid, v_zoom_ratio] of lanes) {
                buildLaneDotsAndCurve(
                  lane,
                  this.widget.left,
                  this.widget.width,
                  this.widget.h_offset,
                  this.widget.h_zoom_ratio,
                  s0,
                  s1,
                  y_mid,
                  v_zoom_ratio,
                  sdx * sampleStep,
                  dots,
                  lines,
                  sampleStep,
                );
              }
            }
          }
        }

        // Render
        this.pipes.render({
          width: this.canvas.width,
          height: this.canvas.height,
          channelSpans,
          channelTints,
          rects,
          dots,
          dotColor: [...WAVE_PRIMARY],
          sampleSpacingPx: sampleSpacing,
          lines,
          lineColor,
          lineThicknessPx: lineThickness,
          columnsAlpha: this.columnsAlpha,
        });
      } else {
        // no sound → clear only
        this.pipes.render({
          width: this.canvas.width,
          height: this.canvas.height,
          channelSpans: [],
          channelTints: [],
          rects: [],
          dots: [],
          dotColor: [...WAVE_PRIMARY],
          sampleSpacingPx: 1,
          lines: [],
          lineColor: [...WAVE_PRIMARY],
          lineThicknessPx: 1.5,
          columnsAlpha: 1,
        });
      }

      this.input.endFrame();
      this.input.beginFrame();
      if (this.widget.isAnimating(this.input)) this.requestFrame();
    };
    this.runningRAF = requestAnimationFrame(loop);
  }
}

/* ----------------------------- Wire up the UI ------------------------------ */

const canvas = document.getElementById("gl");
// Get WebGL2 with AA off (we're drawing filled triangles; AA on edges isn't needed)
const gl = canvas.getContext("webgl2", {
  alpha: false,
  antialias: false,
  depth: false,
  stencil: false,
  desynchronized: true,
  preserveDrawingBuffer: false,
  premultipliedAlpha: false,
  powerPreference: "high-performance",
});
if (!gl) {
  alert("WebGL2 not available");
  throw new Error("WebGL2 not available");
}

// Disable dithering - less fragment work with no visual change on solid UI colors
gl.disable(gl.DITHER);

/* Audio decoding via Web Audio (used by AssetBank and local loads) */
const actx = new (window.AudioContext || window.webkitAudioContext)({
  sampleRate: 44100,
});

const app = new App(gl, canvas, actx);
app.requestFrame();

const fileInput = document.getElementById("fileInput");
const btnSynthetic = document.getElementById("btnSynthetic");
const btnStyle = document.getElementById("btnStyle");
const drop = document.getElementById("drop");
const help = document.getElementById("help");
updateHelp();

function updateHelp() {
  const s = app.widget.sound;
  const sr = s?.sample_rate ?? 0;
  const nch = s?.num_channels ?? 0;
  const len = s?.channels?.[0]?.getLength?.() ?? 0;
  const tl = app.timeline;
  const base = s
    ? `Loaded: ${s.filename || "(buffer)"} • ${nch}ch @ ${sr}Hz • ${len.toLocaleString()} samples`
    : `No audio loaded. Use "Open audio…" or "Load synthetic demo".`;
  help.textContent = tl
    ? `${base} • Timeline: ${tl.tracks.length} tracks @ ${tl.bps} BPS`
    : base;
}

async function loadFile(file) {
  const ab = await file.arrayBuffer();
  const buf = await actx.decodeAudioData(ab.slice(0)); // copy to appease Safari
  await app.widget.openAudioBuffer(buf, file.name);
  updateHelp();
  app.requestFrame();
}

fileInput.addEventListener("change", async (e) => {
  const f = e.target.files?.[0];
  if (!f) return;
  await loadFile(f);
});

btnSynthetic.addEventListener("click", () => {
  app.widget.openSynthetic();
  updateHelp();
  app.requestFrame();
});

/* Toggle Split / Mono */
function setStyleLabel() {
  btnStyle.textContent =
    "Style: " +
    (app.widget.display_style === DisplayStyle.Split ? "Split" : "Mono");
}
btnStyle.addEventListener("click", () => {
  app.widget.cycleDisplayStyle(false);
  setStyleLabel();
  app.requestFrame();
});
setStyleLabel();

/* Smooth slider */
const smoothSlider = document.getElementById("smoothSlider");
const smoothVal = document.getElementById("smoothVal");

function updateSmoothUI() {
  const px = app.computeSmoothRadiusPx ? app.computeSmoothRadiusPx() : 0;
  smoothVal.textContent = String(smoothSlider.value);
  smoothSlider.title = `Envelope smoothing radius ≈ ${px}px`;
}

smoothSlider.addEventListener("input", (e) => {
  app.smooth = +e.target.value / 100.0; // 0..1
  updateSmoothUI();
  app.requestFrame();
});

updateSmoothUI();

/* Canvas interactions */
function canvasPos(evt) {
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(2, devicePixelRatio || 1);
  return {
    x: (evt.clientX - rect.left) * dpr,
    y: (evt.clientY - rect.top) * dpr,
  };
}
canvas.addEventListener("mousemove", (e) => {
  const p = canvasPos(e);
  app.input.onCursor(p.x, p.y);
  if (app.input.mmb || app.input.rmb) app.requestFrame();
});
canvas.addEventListener("mousedown", (e) => {
  if (e.button === 0) {
    // left cycles display style
    app.widget.cycleDisplayStyle(e.shiftKey);
    setStyleLabel();
    app.requestFrame();
    return;
  }
  app.input.onMouseInput(e.button, true);
  app.requestFrame();
});
window.addEventListener("mouseup", (e) => {
  app.input.onMouseInput(e.button, false);
  app.requestFrame();
});

canvas.addEventListener(
  "wheel",
  (e) => {
    app.input.onWheel(e.deltaX, e.deltaY, e.deltaMode, e.metaKey || e.ctrlKey); // treat Ctrl as Cmd-equivalent zoom
    e.preventDefault();
    app.requestFrame();
  },
  { passive: false },
);

window.addEventListener("keydown", (e) => {
  if (e.code === "Escape") return; // no-op
  app.input.onKey(e.code, true);
  app.requestFrame();
});
window.addEventListener("keyup", (e) => {
  app.input.onKey(e.code, false);
});

/* Drag & drop (CORS-free) */
["dragenter", "dragover"].forEach((type) =>
  canvas.addEventListener(type, (e) => {
    e.preventDefault();
    drop.style.display = "grid";
  }),
);
["dragleave", "drop"].forEach((type) =>
  canvas.addEventListener(type, (e) => {
    e.preventDefault();
    drop.style.display = "none";
  }),
);
canvas.addEventListener("drop", async (e) => {
  const f = e.dataTransfer?.files?.[0];
  if (!f) return;
  await loadFile(f);
});

/* Handle resize */
window.addEventListener("resize", () => app.requestFrame());
