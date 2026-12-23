'use strict'
// Loaded before the page is drawn, so that it never flashes in the other theme.
const theme = {
  get choice() {
    try {
      return localStorage.theme || 'auto'
    } catch {
      return 'auto'
    }
  },
  set(value) {
    try {
      localStorage.theme = value
    } catch {}
    this.apply()
  },
  apply() {
    const night = matchMedia('(prefers-color-scheme: dark)').matches
    const dark = this.choice === 'dark' || (this.choice === 'auto' && night)
    document.documentElement.dataset.theme = dark ? 'dark' : 'light'
  },
}
theme.apply()
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => theme.apply())
