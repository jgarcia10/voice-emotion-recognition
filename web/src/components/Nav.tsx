import { NavLink } from 'react-router-dom'

const links = [['/', 'Live demo'], ['/stats', 'Model stats'], ['/compare', 'Comparison'], ['/about', 'About']]

export function Nav() {
  return (
    <header className="sticky top-3 z-20 mx-auto mt-3 flex w-[min(1100px,calc(100%-32px))] items-center justify-between gap-3 glass !rounded-full !py-2 px-4">
      <span className="display text-sm font-semibold tracking-wide">Voice Emotion Lab</span>
      <nav className="flex gap-1 overflow-x-auto text-sm">
        {links.map(([to, label]) => (
          <NavLink key={to} to={to} end className={({ isActive }) =>
            `whitespace-nowrap rounded-full px-3 py-1.5 transition ${isActive ? 'bg-white/15 text-white' : 'text-[var(--muted)] hover:text-white'}`}>
            {label}
          </NavLink>
        ))}
      </nav>
    </header>
  )
}
