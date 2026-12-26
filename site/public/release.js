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

// Regenerate from the published Population coefficients using population/reproduce.py.
// Values refer to the button's cards before card removal, at 50/100 blinds.
const openings = {
  limp: ['You match the 100-chip big blind. River Rat checks.', 5.1951, 22.3699, 10.2907],
  raise: ['You raise to 250. River Rat calls.', 5.1416, 31.1375, 16.5833],
  reraise: ['You raise to 250. River Rat raises to 1,000. You call.', 13.0289, 46.7225, 21.3950],
}
const choices = document.querySelectorAll('[data-line]')
function showLine(key) {
  const [story, ...percentages] = openings[key]
  for (const choice of choices) choice.setAttribute('aria-pressed', String(choice.dataset.line === key))
  document.querySelector('#scenario').textContent = story
  document.querySelectorAll('.prob').forEach((row, i) => {
    row.querySelector('.scale span').style.setProperty('--value', percentages[i] + '%')
    row.querySelector('b').textContent = percentages[i].toFixed(1) + '%'
  })
}
choices.forEach(choice => choice.addEventListener('click', () => showLine(choice.dataset.line)))
