import { Link } from 'react-router-dom';
import { Fragment, memo, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { api } from '../services/api';
import { GLYPHS } from '../../shared/argilla/keys/glyphs';
import { MAX_KEYS, setHot, useStage, useStageValue } from '../scene/stage';
import ScoreCloudSlot from './ScoreCloudSlot';

// Results of any analysis (table, images, audio, video), shared by the upload page, History and the dashboard.
/* eslint-disable react-refresh/only-export-components */

// ── What each data type accepts and what its result cannot tell you ───────────────────────────────
export const KINDS = {
  table: {
    label: 'Table', accept: '.csv', maxMb: 200, noun: 'rows',
    format: 'A CSV with a label column. Text columns with up to 50 distinct values are checked as categories.',
    limits: ['Below about 3% poison the batch verdict is weak; the row list below is still worth reading.',
             'Rows moved towards a victim row with correct labels (feature collision) are found as rows, rarely as cells.'],
  },
  images: {
    label: 'Images', accept: '.zip', maxMb: 500, noun: 'images',
    format: 'A zip with one folder per class (cat/001.png). Up to 6,000 images are used, resized to 32×32.',
    limits: ['Images are checked at 32×32: a trigger smaller than about 1/32 of the image can vanish.',
             'At 1% poison, random label flips are ranked but rarely give a batch verdict (2 of 10 test batches).',
             'Label flips are found well only where general-purpose image features separate the classes (photos of objects, signs); on digits or hundreds of small classes they are rarely found.',
             'With many classes and about 15 images each, clean sets give false alarms (6% at SUSPICIOUS on Tiny-ImageNet).',
             'A smooth, low-frequency trigger added to correctly labelled images is not detected.'],
  },
  audio: {
    label: 'Audio', accept: '.zip', maxMb: 500, noun: 'clips',
    format: 'A zip of uncompressed WAV files (PCM or float) with one folder per class (dog/001.wav). Clips are mixed to mono and padded or trimmed to one length.',
    limits: ['Triggers added to correctly labelled clips (clean-label) are found in speech-like sets with many clips per class, not in small sound-event sets (1 of 20 ESC-50 test batches).',
             'Small sets (a few hundred clips) rarely give a batch verdict at 1% poison.'],
  },
  video: {
    label: 'Video', accept: '.zip', maxMb: 500, noun: 'clips',
    format: 'A zip of video files (mp4, avi, mov, mkv, webm) with one folder per class. 8 frames per clip are checked.',
    limits: ['Only triggers present on every frame were benchmarked; a moving or brief trigger can blur out.',
             'Triggers added to correctly labelled clips (clean-label) are not detected.'],
  },
};

// Verdict cut-offs are -log10 p values calibrated on clean batches (veritas2.verdict_for).
export const VERDICTS = {
  CONFIRMED_POISONED: { title: 'Strong evidence of poisoning', note: 'The evidence passes the 1-in-10,000 false-alarm level. Review the listed items before training.' },
  SUSPICIOUS: { title: 'Evidence of poisoning', note: 'The evidence passes the 1-in-100 false-alarm level. Review the listed items before training.' },
  LOW_RISK: { title: 'Weak evidence of poisoning', note: 'The evidence passes the 1-in-20 false-alarm level only. One clean dataset in twenty looks like this.' },
  CLEAN: { title: 'No evidence of poisoning found', note: 'Below the 1-in-20 false-alarm level. This is not proof the data is clean: see the limits below.' },
  SCREENED: { title: 'Screened without a reference', note: 'Every item was checked against the others. This ranks what to look at first; it is not a verdict.' },
};

// Model-file scan verdicts: [title, note]. Shared by the scanner page and the admin console.
export const MODEL_VERDICTS = {
  DANGEROUS: ['Loading this file can run code', 'It imports something that can run code or reach the system when loaded. Do not load it.'],
  REVIEW: ['Needs a person to look', 'Something in the file could not be verified as a plain data container.'],
  NO_CODE_EXECUTION_FOUND: ['No code execution found', 'Every import is a known data container. This is not a guarantee of safety: load files from strangers in a sandbox anyway.'],
  SAFE_FORMAT: ['Weights-only format', 'This format holds tensors only and cannot contain code.'],
};

// A code the interface does not know (a newer backend, a missing value) is shown as it is, never as another verdict.
export function verdictWords(code) {
  return VERDICTS[code] || { title: code ? `Verdict: ${String(code).replace(/_/g, ' ').toLowerCase()}` : 'No verdict in this result', note: 'This verdict is not one the interface recognises, so no explanation is shown for it.' };
}

export const CHECK_NAMES = {
  label_check: ['Labels', 'labels that do not fit the rest of the row'], shift_check: ['Distribution shift', 'incoming rows a model can tell apart from the reference'],
  resid_check: ['Column consistency', 'rows whose columns no longer fit together'],
  label: ['Labels', 'labels that do not fit the content'], shift: ['Content shift', 'incoming items that look unlike the reference'],
  pixel: ['Pixel statistics', 'patches, noise and blending'], dup: ['Near-duplicates', 'copies of the same item'],
  cell: ['Shared patch', 'one local pattern repeated across items'], resid: ['Shared faint pattern', 'a faint pattern repeated across items'],
  chroma: ['Colour noise', 'noise in flat regions'],
  sig: ['Within-class pattern', 'a pattern shared by part of one class, labels left correct'],
};

const SCALE_MAX = 8;
const TICKS = [[1.3, '1/20'], [2, '1/100'], [4, '1/10⁴']];   // false-alarm levels of the verdict cut-offs
const evLevel = (e) => (e >= 4 ? 3 : e >= 2 ? 2 : e >= 1.3 ? 1 : 0);
// what a meter's number means, for screen readers (the ticks say the same thing visually)
const LEVEL_WORDS = ['below the 1-in-20 false-alarm level', 'past the 1-in-20 false-alarm level',
  'past the 1-in-100 false-alarm level', 'past the 1-in-10,000 false-alarm level'];
export const fmt = (n) => (typeof n === 'number' ? n.toLocaleString('en') : n);

// Saved results carry their source; this maps it to the data type.
export const KIND_OF_SOURCE = { upload: 'table', real_dataset: 'table', image_upload: 'images', audio_upload: 'audio', video_upload: 'video' };

// ── Result ────────────────────────────────────────────────────────────────────────────────────────
function normalise(kind, r) {
  if (kind === 'table') {
    const lr = r.layer_results || {};
    const checks = ['label_check', 'shift_check', 'resid_check'].filter((k) => lr[k])
      .map((k) => ({ key: k, evidence: typeof lr[k].evidence === 'number' ? lr[k].evidence : null, inRanking: k === 'label_check' ? lr[k].ran !== false : !!lr[k].in_row_ranking }));
    const info = r.dataset_info || {};
    return { verdict: r.verdict, checks, nIncoming: r.n_samples, nReference: info.reference_split, profile: r.attack_profile,
             cells: r.suspicious_cells || [], items: null, notes: [...(info.warnings || []), ...(r.warnings || [])] };
  }
  const info = r.dataset_info || {};
  const checks = Object.entries(r.checks || {}).map(([key, c]) => ({ key, evidence: typeof c.evidence === 'number' ? c.evidence : null, inRanking: c.in_row_ranking }));
  return { verdict: r.verdict, checks, nIncoming: info.n_incoming, nReference: info.n_reference, profile: null, cells: null,
           items: r.flagged_images || r.flagged_clips || [], nFlagged: r.n_flagged, leading: r.leading_check, notes: info.warnings || [] };
}

function Verdict({ kind, res }) {
  const v = verdictWords(res.verdict);
  return (
    <div className="in-verdict">
      <div className="in-gauge" data-v={res.verdict} aria-hidden="true"><i /></div>
      <div>
        <h2 className="in-verdict-title">{v.title}</h2>
        <p className="in-verdict-note">{v.note}</p>
        <ul className="in-facts">
          <li><b className="in-num">{fmt(res.nIncoming)}</b> incoming {KINDS[kind].noun} checked</li>
          <li>against <b className="in-num">{fmt(res.nReference)}</b> reference {KINDS[kind].noun}</li>
          {res.leading && <li>strongest check: <b>{(CHECK_NAMES[res.leading] || [res.leading])[0]}</b></li>}
        </ul>
        <div className="in-limits">{KINDS[kind].limits.map((l) => <span key={l}>{l}</span>)}</div>
      </div>
    </div>
  );
}

function EvidenceMeters({ checks }) {
  const pct = (x) => `${(Math.min(x, SCALE_MAX) / SCALE_MAX) * 100}%`;
  return (
    <div className="in-meters" role="list">
      <div className="in-scale-head" aria-hidden="true">
        <div />
        <div style={{ position: 'relative' }}>
          {TICKS.map(([x, l]) => <span key={x} className="in-tick-label" data-x={x} style={{ left: pct(x), top: 2 }}>{l}</span>)}
        </div>
        <div />
      </div>
      {checks.map((c) => {
        const [name, what] = CHECK_NAMES[c.key] || [c.key, ''];
        return (
          <div key={c.key} className="in-meter" role="listitem">
            <div className="in-meter-name">{name}<small>{what}</small></div>
            <div className="in-track" role="img" aria-label={c.evidence == null ? `${name}: not reported` : `${name}: evidence ${c.evidence.toFixed(1)}, ${LEVEL_WORDS[evLevel(c.evidence)]}${c.inRanking ? '' : ', not used in the ranking'}`}>
              {c.evidence > 0 && <div className="in-fill" data-v={evLevel(c.evidence)} style={{ width: pct(c.evidence) }} />}
              {TICKS.map(([x]) => <span key={x} className="in-tick" style={{ left: pct(x) }} />)}
            </div>
            <div className="in-meter-val in-num">{c.evidence == null ? '—' : c.evidence >= SCALE_MAX ? `>${SCALE_MAX}` : c.evidence.toFixed(1)}
              <small>{c.inRanking ? 'ranked' : 'not ranked'}</small></div>
          </div>
        );
      })}
    </div>
  );
}

export const ATTACK_NAMES = {
  label_flip_random: 'Random label flipping', label_flip_targeted: 'Targeted label flipping', backdoor_ood: 'Backdoor trigger, out-of-range values',
  backdoor_inrange: 'Backdoor trigger, in-range values', feature_collision: 'Feature collision (clean-label)', covariate_shift: 'Covariate shift or corrupted source',
};
const FEATURE_NAMES = {
  label_evidence: 'Label check evidence', shift_evidence: 'Shift check evidence', resid_evidence: 'Column consistency evidence',
  label_blamed: 'Share of rows whose label is the top cell', trigger_columns: 'Share whose top cell is in the 3 commonest columns',
  label_concentration: 'Over-representation of their commonest label', out_of_range: 'Share with a value outside the reference range',
  tightness: 'Spread of the rows relative to the reference', unusual_columns: 'Share of their columns that look unusual',
};

function AttackProfile({ profile }) {
  const probs = Object.entries(profile.probabilities).sort((a, b) => b[1] - a[1]);
  return (
    <div className="in-profile">
      <div>
        <p className="in-profile-name">{ATTACK_NAMES[profile.likely] || profile.label}</p>
        <p className="in-sub">The closest of the six attacks Veritas was benchmarked on. On held-out data it names the exact attack 74% of the time and the right kind 86%. An attack of another kind still gets one of these names.</p>
      </div>
      <div>
        <div className="in-probs">
          {probs.map(([k, p]) => (
            <div key={k} className="in-prob" data-top={k === profile.likely}>
              <span>{ATTACK_NAMES[k] || k}</span>
              <div className="in-prob-bar" style={{ width: `${Math.max(p * 100, 1)}%` }} />
              <span className="in-num" style={{ textAlign: 'right' }}>{Math.round(p * 100)}%</span>
            </div>
          ))}
        </div>
        <details className="in-details">
          <summary>What the suspicious rows have in common</summary>
          <div className="in-kv">
            {Object.entries(profile.features).map(([k, v]) => <Fragment key={k}><span>{FEATURE_NAMES[k] || k}</span><span className="in-num">{v}</span></Fragment>)}
          </div>
        </details>
      </div>
    </div>
  );
}

function toCsv(rows) {
  const esc = (x) => `"${String(x ?? '').replace(/"/g, '""')}"`;
  return rows.map((r) => r.map(esc).join(',')).join('\n');
}
function download(name, text) {
  const url = URL.createObjectURL(new Blob([text], { type: 'text/csv' }));
  const a = document.createElement('a');
  a.href = url; a.download = name; a.click();
  URL.revokeObjectURL(url);
}

// The stage beside "Rows to review": the world sets one key per listed item there (scene/ResultKeys.jsx), most
// suspicious first, lifted by rank only. The legend is the first letter of the item's top column or its class.
const legend = (s) => {
  const i = GLYPHS.indexOf(String(s ?? '').trim().charAt(0).toUpperCase());
  return i < 0 ? GLYPHS.indexOf('*') : i;
};
function ReviewKeys({ kind, rows }) {
  const ref = useRef(null);
  const items = useMemo(() => (rows.length ? rows.slice(0, MAX_KEYS).map((r) => ({ glyph: legend(kind === 'table' ? r.cells?.[0]?.column : r.class) })) : null), [kind, rows]);
  useStage('keys', ref, { items });
  return <div className="in-keys-stage" ref={ref} aria-hidden="true" />;
}

function ReviewHead({ kind, rows, children }) {
  return (
    <div className="in-review-head">
      <div>{children}</div>
      <ReviewKeys kind={kind} rows={rows} />
    </div>
  );
}

// The id the result is stored under (same order as the server's save_result).
const resultIdOf = (raw) => raw.job_id || raw.dataset_id || raw.dataset_info?.dataset_id || null;

// Trial marks: the person's own "real problem" / "fine" per listed item. Null while unavailable (no id, or not theirs).
// `mark` keeps one identity per result (it reads the marks through a ref), so the memoised rows are not all re-rendered.
function useMarks(resultId) {
  const [loaded, setLoaded] = useState({ id: null, map: {} });
  useEffect(() => {
    let live = true;
    if (resultId) api.getMarks(resultId).then((d) => live && setLoaded({ id: resultId, map: Object.fromEntries(d.marks.map((m) => [m.item, m.verdict])) })).catch(() => {});
    return () => { live = false; };
  }, [resultId]);
  const marks = resultId && loaded.id === resultId ? loaded.map : null;
  const marksRef = useRef(marks);
  useEffect(() => { marksRef.current = marks; }, [marks]);
  const mark = useCallback((item, rank, verdict) => {
    const before = marksRef.current?.[item];
    const next = before === verdict ? null : verdict;       // clicking the active one clears it
    const put = (v) => setLoaded((l) => { const map = { ...l.map }; if (v) map[item] = v; else delete map[item]; return { ...l, map }; });
    put(next);
    api.setMark(resultId, item, rank, next).catch(() => put(before));
  }, [resultId]);
  return [marks, mark];
}

// One listed row. Memoised: hovering a row changes `isHot` for two rows only, and marking one changes `verdict` for
// that row only, so the other rows are not re-rendered. `onMark` is null when marks are unavailable (no column).
const FlaggedRow = memo(function FlaggedRow({ r, i, table, sync, isHot, item, verdict, onMark }) {
  const props = sync ? { onMouseEnter: () => setHot(i), onMouseLeave: () => setHot(-1), 'data-hot': isHot || undefined } : {};
  const check = onMark && (
    <td data-label="Your check"><span className="in-actions">
      {[['bad', 'Real problem'], ['fine', 'Fine']].map(([v, label]) => (
        <button key={v} type="button" className="in-btn in-btn-quiet" aria-pressed={verdict === v}
          aria-label={`${label}: ${item}`} onClick={() => onMark(item, i, v)}>{label}</button>
      ))}
    </span></td>
  );
  return table ? (
    <tr {...props}>
      <td className="in-num" data-label="Line in your file">{r.csv_line}</td>
      <td className="in-num" data-label="Row score">{r.row_score.toFixed(2)}</td>
      <td data-label="Most suspicious cells">{r.cells.map((c) => (
        <span key={c.column} className="in-cell"><b>{c.column}</b><em>{String(c.value)}</em><small>{c.score.toFixed(1)}</small></span>
      ))}</td>
      {check}
    </tr>
  ) : (
    <tr {...props}>
      <td className="in-path" data-label="File">{r.file}</td>
      <td className="in-tag" data-label="Class">{r.class ?? 'none'}</td>
      <td className="in-num" data-label="Score">{r.score.toFixed(2)}</td>
      <td className="in-tag" data-label="Flagged by">{(CHECK_NAMES[r.check] || [r.check])[0]}</td>
      {check}
    </tr>
  );
});

function FlaggedTable({ kind, res, keys = false, resultId = null }) {
  const [showAll, setShowAll] = useState(false);
  const [marks, mark] = useMarks(resultId);
  const hot = useStageValue('hot');
  const table = kind === 'table';
  const rows = table ? res.cells : res.items;
  if (!rows.length) {
    return <p className="in-empty">Nothing is listed: items are listed only when the batch reaches the 1-in-100 false-alarm level, so a weak result does not send you chasing noise.</p>;
  }
  const shown = showAll ? rows : rows.slice(0, 100);
  const exportCsv = () => download(table ? 'veritas-suspicious-rows.csv' : `veritas-flagged-${kind}.csv`, toCsv(table
    ? [['line', 'row_score', 'column', 'value', 'cell_score'], ...rows.flatMap((r) => r.cells.map((c) => [r.csv_line, r.row_score, c.column, c.value, c.score]))]
    : [['file', 'class', 'score', 'check'], ...rows.map((r) => [r.file, r.class, r.score, r.check])]));
  return (
    <>
      {/* The model card's real-error test (human-confirmed label errors in CIFAR-10/100 and MNIST) is image-only. */}
      <p className="in-hint" data-testid="list-caveat">
        A screening list, not proof: check each item before you act on it.
        {kind === 'images' && <> On real, human-confirmed label errors only 2-16% of the listed images were confirmed errors (<Link to="/benchmarks">how it was measured</Link>).</>}
      </p>
      <div className="in-table-wrap">
        {/* below 860 px each row becomes a labelled card, so a phone never has to scroll sideways or cut a value */}
        <table className="in-table in-table-stack">
          <thead>
            {table
              ? <tr><th className="in-right">Line</th><th className="in-right">Row score</th><th>Most suspicious cells (column, value, score)</th>{marks && <th>Your check</th>}</tr>
              : <tr><th>File</th><th>Class</th><th className="in-right">Score</th><th>Flagged by</th>{marks && <th>Your check</th>}</tr>}
          </thead>
          <tbody>
            {shown.map((r, i) => {
              // the first rows have keys in the world: the row and its key light up together
              const sync = keys && i < MAX_KEYS;
              const item = table ? `line ${r.csv_line}` : r.file;
              return <FlaggedRow key={i} r={r} i={i} table={table} sync={sync} isHot={sync && hot === i}
                item={item} verdict={marks?.[item]} onMark={marks ? mark : null} />;
            })}
          </tbody>
        </table>
      </div>
      {marks && <p className="in-sub">Your marks are saved with this result and used to measure how often listed items are real problems.</p>}
      <div className="in-table-foot">
        <span className="in-num">{fmt(rows.length)} listed{!table && res.nFlagged > rows.length ? ` of ${fmt(res.nFlagged)} flagged` : ''}, most suspicious first.{table ? ' Line 1 is the header row.' : ''}</span>
        <span className="in-actions">
          {rows.length > 100 && <button className="in-btn in-btn-quiet" onClick={() => setShowAll(!showAll)}>{showAll ? 'Show first 100' : `Show all ${fmt(rows.length)}`}</button>}
          <button className="in-btn in-btn-quiet" onClick={exportCsv}>Download CSV</button>
        </span>
      </div>
    </>
  );
}

// No trusted reference: ranked lists per check, deliberately without a verdict.
function Screening({ kind, raw }) {
  const noun = KINDS[kind].noun;
  const notes = raw.dataset_info?.warnings || [];
  return (
    <div className="in-result">
      <section className="in-section">
        <div className="in-verdict">
          <div className="in-gauge" aria-hidden="true"><i /></div>
          <div>
            <h2 className="in-verdict-title">Screened without a reference</h2>
            <p className="in-verdict-note">Every one of the {fmt(raw.n_samples)} {noun} was checked against the others. This ranks what to look at first; without data you trust it cannot say whether the set is poisoned.</p>
            <div className="in-limits">
              <span>Label flips and trigger patterns are found this way; changes that look like ordinary data (feature collisions, a shifted source) are not.</span>
              <span>The top of each list is worth a look even when nothing is wrong: compare a few items with ones you know.</span>
            </div>
          </div>
        </div>
      </section>
      {Object.entries(raw.lists || {}).map(([key, items], li) => {
        const head = (
          <>
            <h2 className="in-h2">{raw.checks?.[key]?.description || key}</h2>
            <p className="in-sub">The {fmt(items.length)} highest-ranked {noun} for this check, most unusual first.</p>
          </>
        );
        return (
          <section key={key} className="in-section">
            {li === 0 ? <ReviewHead kind={kind} rows={items}>{head}</ReviewHead> : head}
            <FlaggedTable kind={kind} res={kind === 'table' ? { cells: items } : { items, nFlagged: items.length }} keys={li === 0} resultId={resultIdOf(raw)} />
          </section>
        );
      })}
      {notes.length > 0 && (
        <section className="in-section">
          <h3 className="in-h3">Notes from reading your data</h3>
          <ul className="in-notes">{notes.map((n) => <li key={n}>{n}</li>)}</ul>
        </section>
      )}
    </div>
  );
}

export function Result({ kind, raw }) {
  if (raw.mode === 'self_check') return <Screening kind={kind} raw={raw} />;
  const res = normalise(kind, raw);
  return (
    // evidence before verdict (docs/PRODUCT.md, principle 1): what each check measured, then the conclusion
    <div className="in-result">
      <section className="in-section">
        <h2 className="in-h2">Evidence from each check</h2>
        <p className="in-sub">Each bar is −log₁₀ of a p-value measured against your reference: further right means harder to explain by chance. Ticks mark the false-alarm levels of the verdicts. The verdict below uses the strongest check.</p>
        <EvidenceMeters checks={res.checks} />
      </section>
      <section className="in-section"><Verdict kind={kind} res={res} /></section>
      {raw.layer_results?.row_flags?.row_scores?.length > 0 && (
        <section className="in-section">
          <h2 className="in-h2">Every row, scored</h2>
          <p className="in-sub">One point per row of your file; the higher a point, the higher its row score. Rows flagged as suspicious are terracotta. A large file shows every flagged row and an even sample of the rest.</p>
          <ScoreCloudSlot scores={raw.layer_results.row_flags.row_scores} flagged={raw.layer_results.row_flags.flagged_indices_incoming || []} />
        </section>
      )}
      {res.profile && (
        <section className="in-section">
          <h2 className="in-h2">What the suspicious rows look like</h2>
          <AttackProfile profile={res.profile} />
        </section>
      )}
      <section className="in-section">
        <ReviewHead kind={kind} rows={kind === 'table' ? res.cells : res.items}>
          <h2 className="in-h2">{kind === 'table' ? 'Rows to review' : `${KINDS[kind].label} to review`}</h2>
        </ReviewHead>
        <FlaggedTable kind={kind} res={res} keys resultId={resultIdOf(raw)} />
      </section>
      {res.notes.length > 0 && (
        <section className="in-section">
          <h3 className="in-h3">Notes from reading your data</h3>
          <ul className="in-notes">{res.notes.map((n) => <li key={n}>{n}</li>)}</ul>
        </section>
      )}
    </div>
  );
}

