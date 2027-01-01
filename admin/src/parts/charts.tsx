import { useMemo, useState } from 'react'
import type { Day, HeartCycle, Verdict } from '../api'
import { VERDICT, VERDICTS, day as dayLabel, num } from '../format'

// Stacked columns: checks per day by verdict. Verdict colours are reserved status colours; "urgent" is also hatched, because
// next to "signs" it is hard to tell apart for colour-blind readers. Legend above, tooltip on hover, the same numbers as a table.
const H = 200
const PAD = { top: 12, right: 8, bottom: 26, left: 32 }

function ticks(max: number): number[] {
  if (max <= 4) return Array.from({ length: max + 1 }, (_, i) => i)
  const step = [1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000].find((s) => max / s <= 4) ?? Math.ceil(max / 4)
  const out = []
  for (let v = 0; v <= max + step - 1; v += step) out.push(v)
  return out
}

export function DailyChart({ series }: { series: Day[] }) {
  const [hover, setHover] = useState<number | null>(null)
  const [table, setTable] = useState(false)
  const totals = series.map((d) => VERDICTS.reduce((a, v) => a + d[v], 0))
  const max = Math.max(1, ...totals)
  const ys = ticks(max)
  const top = ys[ys.length - 1]
  const W = 720
  const inner = W - PAD.left - PAD.right
  const band = inner / series.length
  const bar = Math.min(24, band * 0.62)
  const y = (v: number) => PAD.top + (H - PAD.top - PAD.bottom) * (1 - v / top)
  const sum = totals.reduce((a, b) => a + b, 0)

  const columns = useMemo(() => series.map((d, i) => {
    const x = PAD.left + band * i + (band - bar) / 2
    let acc = 0
    const parts = VERDICTS.filter((v) => d[v] > 0).map((v) => {
      const y0 = y(acc)
      acc += d[v]
      return { v, y: y(acc), h: y0 - y(acc) }
    })
    return { x, parts }
  }), [series, band, bar, top]) // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <div className="chart">
      <div className="chart-bar">
        <div className="legend">
          {VERDICTS.map((v) => (
            <span key={v}><i className={`sw v-${v}`} />{VERDICT[v].short}</span>
          ))}
        </div>
        <button className="btn ghost sm" onClick={() => setTable(!table)} aria-pressed={table}>{table ? 'График' : 'Таблица'}</button>
      </div>
      {table ? (
        <table className="grid compact">
          <thead><tr><th>День</th>{VERDICTS.map((v) => <th key={v} className="r">{VERDICT[v].short}</th>)}<th className="r">всего</th></tr></thead>
          <tbody>
            {series.map((d, i) => (
              <tr key={d.day}><td>{dayLabel(d.day)}</td>{VERDICTS.map((v) => <td key={v} className="r mono">{d[v]}</td>)}<td className="r mono">{totals[i]}</td></tr>
            ))}
          </tbody>
        </table>
      ) : sum === 0 ? (
        <div className="chart-empty">За этот период проверок не было</div>
      ) : (
        <div className="chart-plot" onMouseLeave={() => setHover(null)}>
          <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Проверки по дням, всего ${sum}`}>
            <defs>
              <pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
                <rect width="6" height="6" fill="var(--urgent)" />
                <line x1="0" y1="0" x2="0" y2="6" stroke="var(--card)" strokeWidth="2.2" />
              </pattern>
            </defs>
            {ys.map((t) => (
              <g key={t}>
                <line x1={PAD.left} x2={W - PAD.right} y1={y(t)} y2={y(t)} className="gridline" />
                <text x={PAD.left - 8} y={y(t) + 4} className="axis" textAnchor="end">{num(t)}</text>
              </g>
            ))}
            {columns.map((c, i) => (
              <g key={series[i].day}>
                {hover === i && <rect x={PAD.left + band * i} y={PAD.top} width={band} height={H - PAD.top - PAD.bottom} className="hoverband" />}
                {c.parts.map((p, k) => {
                  const last = k === c.parts.length - 1
                  const h = Math.max(0, p.h - (k > 0 ? 2 : 0))     // 2px surface gap between segments
                  const r = last ? Math.min(4, h / 2) : 0
                  const x0 = c.x, x1 = c.x + bar, y0 = p.y, y1 = p.y + h
                  const d = r
                    ? `M${x0},${y1}V${y0 + r}Q${x0},${y0} ${x0 + r},${y0}H${x1 - r}Q${x1},${y0} ${x1},${y0 + r}V${y1}Z`
                    : `M${x0},${y1}V${y0}H${x1}V${y1}Z`
                  return <path key={p.v} d={d} className={`bar-seg v-${p.v}`} style={p.v === 'urgent' ? { fill: 'url(#hatch)' } : undefined} />
                })}
                {(i % Math.ceil(series.length / 7) === 0 || i === series.length - 1) && (
                  <text x={PAD.left + band * i + band / 2} y={H - 8} className="axis" textAnchor="middle">{dayLabel(series[i].day)}</text>
                )}
                <rect x={PAD.left + band * i} y={0} width={band} height={H} fill="transparent" onMouseEnter={() => setHover(i)} />
              </g>
            ))}
          </svg>
          {hover !== null && (
            <div className="tip" style={{ left: `${((PAD.left + band * hover + band / 2) / W) * 100}%` }}>
              <b>{dayLabel(series[hover].day)}</b>
              {VERDICTS.map((v) => (
                <div key={v}><i className={`sw v-${v}`} />{VERDICT[v].short}<span className="mono">{series[hover][v]}</span></div>
              ))}
              <div className="tip-total">всего<span className="mono">{totals[hover]}</span></div>
            </div>
          )}
        </div>
      )}
    </div>
  )
}

// Share of verdicts as one thin bar with labels underneath (identity never by colour alone).
export function Split({ counts }: { counts: Record<Verdict, number> }) {
  const total = VERDICTS.reduce((a, v) => a + counts[v], 0)
  if (!total) return <div className="chart-empty small">Нет данных</div>
  return (
    <div className="split">
      <div className="split-bar">
        {VERDICTS.filter((v) => counts[v] > 0).map((v) => (
          <i key={v} className={`v-${v}${v === 'urgent' ? ' hatched' : ''}`} style={{ flexGrow: counts[v] }} title={`${VERDICT[v].short}: ${counts[v]}`} />
        ))}
      </div>
      <ul>
        {VERDICTS.map((v) => (
          <li key={v}>
            <i className={`sw v-${v}`} />
            <span>{VERDICT[v].short}</span>
            <b className="mono">{counts[v]}</b>
            <small className="mono">{Math.round((counts[v] / total) * 100)}%</small>
          </li>
        ))}
      </ul>
    </div>
  )
}

// Loudness of a recording (400 points) and, for the children's model, where the network listened (100 bins).
export function Envelope({ values, attention }: { values: number[]; attention?: number[] }) {
  const W = 400, Hh = 56
  const path = values.map((v, i) => `${i ? 'L' : 'M'}${i},${Hh / 2 - (v * Hh) / 2.2}`).join('') +
    values.slice().reverse().map((v, i) => `L${values.length - 1 - i},${Hh / 2 + (v * Hh) / 2.2}`).join('') + 'Z'
  return (
    <svg className="envelope" viewBox={`0 0 ${W} ${Hh}`} preserveAspectRatio="none" aria-hidden="true">
      {attention?.map((a, i) => a > 0.35 && (
        <rect key={i} x={(i / attention.length) * W} y={0} width={W / attention.length + 0.5} height={Hh} className="attn" style={{ opacity: a * 0.5 }} />
      ))}
      <path d={path} className="wave" />
    </svg>
  )
}

// One heartbeat of a recording, as in the app (ios/App/Design/Drawings.swift): the tones dark, the quiet parts pale, a murmur in the
// colour of "signs", and only when the verdict hears one.
export function Heartbeat({ beat, murmur }: { beat: HeartCycle; murmur: boolean }) {
  const n = beat.curve.length, W = 360, Hh = 72
  const kind = (i: number) => {
    const t = (i + 0.5) / (n - 1)
    if (t < beat.s1_end || (t > beat.s2_start && t < beat.s2_end)) return 'tone'
    return murmur && ((beat.murmur[i] ?? 0) + (beat.murmur[i + 1] ?? 0)) / 2 > 0.5 ? 'murmur' : 'quiet'
  }
  const runs: { from: number; to: number; kind: string }[] = []
  for (let i = 0; i < n - 1; i++) {
    const k = kind(i), last = runs[runs.length - 1]
    if (last?.kind === k) last.to = i + 1
    else runs.push({ from: i, to: i + 1, kind: k })
  }
  const x = (i: number) => (i / (n - 1)) * W, y = (i: number) => Hh * (1 - Math.max(beat.curve[i], 0.02))
  const shape = (r: { from: number; to: number }) =>
    `M${x(r.from)},${Hh}` + beat.curve.slice(r.from, r.to + 1).map((_, j) => `L${x(r.from + j)},${y(r.from + j)}`).join('') + `L${x(r.to)},${Hh}Z`
  return (
    <figure className="beat">
      <svg viewBox={`0 0 ${W} ${Hh}`} preserveAspectRatio="none" aria-hidden="true">
        {runs.map((r) => <path key={r.from} d={shape(r)} className={r.kind} />)}
      </svg>
      <div className="beat-tones" aria-hidden="true">
        <span style={{ left: `${beat.s1_end * 50}%` }}>I тон</span>
        <span style={{ left: `${(beat.s2_start + beat.s2_end) * 50}%` }}>II тон</span>
      </div>
      <figcaption>Один удар: среднее по {beat.beats}, длится {(beat.cycle_ms / 1000).toFixed(2).replace('.', ',')} с</figcaption>
    </figure>
  )
}
