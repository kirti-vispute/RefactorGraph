import { expect, test } from '@playwright/test'
import { MOCK_ANALYSIS } from '../src/testFixtures.js'

const noSideScroll = (page) =>
  page.evaluate(() => document.documentElement.scrollWidth <= document.documentElement.clientWidth)

test('input page renders and switches mode without sideways scroll', async ({ page }) => {
  await page.goto('/')
  await expect(page.getByRole('heading', { level: 1 })).toContainText('Find what to refactor')
  expect(await noSideScroll(page)).toBe(true)
  await page.getByRole('tab', { name: 'Pull request' }).click()
  await expect(page.getByRole('heading', { level: 1 })).toContainText('What smells did this PR add?')
  expect(await noSideScroll(page)).toBe(true)
})

test('single-file analysis shows the results page', async ({ page }) => {
  await page.route('**/analyze', (route) => route.fulfill({ json: MOCK_ANALYSIS }))
  await page.goto('/')
  await page.getByPlaceholder(/class OrderProcessor/).fill('class Course:\n    pass')
  await page.getByRole('button', { name: 'Analyze Code' }).click()
  await expect(page.getByRole('heading', { name: 'Detection Summary' })).toBeVisible()
  expect(await noSideScroll(page)).toBe(true)
})

test('graph switches to 3D and back', async ({ page }) => {
  await page.route('**/analyze', (route) => route.fulfill({ json: MOCK_ANALYSIS }))
  await page.goto('/')
  await page.getByPlaceholder(/class OrderProcessor/).fill('class Course:\n    pass')
  await page.getByRole('button', { name: 'Analyze Code' }).click()
  await page.getByRole('button', { name: '3D', exact: true }).click()
  await expect(page.getByRole('img', { name: /3D graph/ }).locator('canvas')).toBeVisible()
  await page.getByRole('button', { name: '2D', exact: true }).click()
  await expect(page.getByRole('img', { name: /3D graph/ })).toHaveCount(0)
  expect(await noSideScroll(page)).toBe(true)
})
