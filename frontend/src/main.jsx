import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './index.css'
import App from './App.jsx'
import { DEMO } from './api'

createRoot(document.getElementById('root')).render(
  <StrictMode>
    {DEMO && (
      <p className="border-b px-4 py-2 text-center text-[12px]">
        Demo with saved results from real runs. Try "Try a sample", repository pallets/itsdangerous, or pull request
        pallets/click#2784. <a className="underline" href="https://github.com/kirti-vispute/RefactorGraph">Source and live setup</a>
      </p>
    )}
    <App />
  </StrictMode>,
)
