import { emotionLabel } from '../lib/emotions'

export function ConfusionMatrix({ classes, matrix }: { classes: string[]; matrix: number[][] }) {
  return (
    <div className="overflow-x-auto">
      <table aria-label="Confusion matrix, rows are true labels" className="w-full border-separate border-spacing-1 text-xs">
        <thead><tr><th className="text-left font-normal text-[var(--muted)]">true ↓ / predicted →</th>
          {classes.map((c) => <th key={c} scope="col" className="font-medium">{emotionLabel(c)}</th>)}</tr></thead>
        <tbody>{matrix.map((row, i) => {
          const total = row.reduce((a, b) => a + b, 0) || 1
          return (<tr key={classes[i]}><th scope="row" className="pr-2 text-right font-medium">{emotionLabel(classes[i])}</th>
            {row.map((n, j) => {
              const share = n / total
              return <td key={j} title={`${(share * 100).toFixed(0)}% of true ${classes[i]}`}
                className="rounded-md py-2 text-center tabular-nums"
                style={{ background: `rgba(124,140,255,${0.06 + share * 0.85})`, color: share > 0.55 ? '#0b1020' : 'var(--text)',
                  outline: i === j ? '1px solid rgba(255,255,255,.35)' : undefined }}>{n}</td>
            })}</tr>)
        })}</tbody>
      </table>
    </div>
  )
}
