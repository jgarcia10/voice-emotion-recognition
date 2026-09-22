import { useState } from 'react'
import { BrowserRouter, Route, Routes } from 'react-router-dom'
import { Backdrop } from './components/Backdrop'
import { Nav } from './components/Nav'
import About from './pages/About'
import Compare from './pages/Compare'
import Demo from './pages/Demo'
import Stats from './pages/Stats'

export default function App() {
  const [tint, setTint] = useState<string>()
  return (
    <BrowserRouter>
      <Backdrop tint={tint} />
      <Nav />
      <main className="mx-auto w-[min(1100px,calc(100%-32px))] py-8">
        <Routes>
          <Route path="/" element={<Demo onEmotion={setTint} />} />
          <Route path="/stats" element={<Stats />} />
          <Route path="/compare" element={<Compare />} />
          <Route path="/about" element={<About />} />
        </Routes>
      </main>
    </BrowserRouter>
  )
}
