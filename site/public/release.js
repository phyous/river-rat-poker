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

// The big blind is 100 chips at this table. Only the display units change.
const units = document.querySelector('.units')
const scores = document.querySelectorAll('[data-bb]')
function setUnit(unit) {
  const chips = unit === 'chips'
  const format = new Intl.NumberFormat('en-US', {maximumFractionDigits: chips ? 0 : 1,
    minimumFractionDigits: chips ? 0 : 1, signDisplay: 'exceptZero'})
  for (const button of units.querySelectorAll('button')) {
    button.setAttribute('aria-pressed', String(button.dataset.unit === unit))
  }
  for (const value of scores) {
    const amount = Number(value.dataset.bb) * (chips ? 100 : 1)
    const text = format.format(amount).replace('-', '−')
    value.textContent = value.hasAttribute('data-unsigned') ? text.replace(/^\+/, '') : text
  }
  document.querySelector('#unit-label').textContent = chips ? 'Chips / 100' : 'bb/100'
  document.querySelector('#unit-note').textContent = chips
    ? 'All scores use our table’s 100-chip big blind. Higher is better.'
    : 'One big blind is 100 chips at our table. Higher is better.'
}
for (const button of units.querySelectorAll('button')) {
  button.addEventListener('click', () => setUnit(button.dataset.unit))
}
units.hidden = false
