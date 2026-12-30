const menuButton = document.querySelector('.menu-button')
const menu = document.querySelector('#menu')

function setMenu(open) {
  menuButton.setAttribute('aria-expanded', String(open))
  menu.classList.toggle('open', open)
}
menuButton.addEventListener('click', () => setMenu(!menu.classList.contains('open')))
document.addEventListener('click', event => {
  if (!menuButton.contains(event.target)) setMenu(false)
})
document.addEventListener('keydown', event => {
  if (event.key === 'Escape' && menu.classList.contains('open')) {
    setMenu(false)
    menuButton.focus()
  }
})
document.addEventListener('focusin', event => {
  if (!event.target.closest('.mast')) setMenu(false)
})

// Frequencies from the shipped WebAssembly player. See site/test_specialist.mjs.
// RiverRat has posted 100 chips and faces an opening raise to 250.
const frequencies = {
  different: [90.42, 0.35, 9.23],
  same: [0, 33.73, 66.27],
}
const hands = document.querySelectorAll('[data-hand]')
function showHand(key) {
  for (const hand of hands) hand.setAttribute('aria-pressed', String(hand.dataset.hand === key))
  document.querySelectorAll('.prob').forEach((row, i) => {
    const value = frequencies[key][i]
    row.querySelector('.scale span').style.setProperty('--value', value + '%')
    row.querySelector('b').textContent = value ? (Math.round(value * 10) / 10).toFixed(1) + '%' : '0%'
  })
}
hands.forEach(hand => hand.addEventListener('click', () => showHand(hand.dataset.hand)))

// Each comparison uses just one scoring method. Preserve both if JavaScript is unavailable.
const chart = document.querySelector('.chart')
const measures = chart.querySelectorAll('[data-measure]')
const panels = chart.querySelectorAll('[data-results]')
function showMeasure(key) {
  for (const button of measures) button.setAttribute('aria-pressed', String(button.dataset.measure === key))
  for (const panel of panels) panel.hidden = panel.dataset.results !== key
}
for (const button of measures) button.addEventListener('click', () => showMeasure(button.dataset.measure))
showMeasure('adjusted')
chart.querySelector('.chart-actions').hidden = false
