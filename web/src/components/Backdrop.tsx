export function Backdrop({ tint = '#7c8cff' }: { tint?: string }) {
  return (
    <div aria-hidden className="pointer-events-none fixed inset-0 -z-10 overflow-hidden">
      <div className="blob" style={{ width: '46vw', height: '46vw', left: '-10vw', top: '-12vh',
        background: tint, transition: 'background 1.2s ease', animation: 'drift-a 26s ease-in-out infinite' }} />
      <div className="blob" style={{ width: '40vw', height: '40vw', right: '-8vw', top: '18vh',
        background: '#22d3ee', animation: 'drift-b 32s ease-in-out infinite' }} />
      <div className="blob" style={{ width: '38vw', height: '38vw', left: '28vw', bottom: '-20vh',
        background: '#a855f7', animation: 'drift-c 38s ease-in-out infinite' }} />
      <div className="absolute inset-0" style={{ background: 'radial-gradient(ellipse at center, transparent 0%, var(--bg) 78%)' }} />
    </div>
  )
}
