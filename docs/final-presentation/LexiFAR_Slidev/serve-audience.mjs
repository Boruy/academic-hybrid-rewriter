import { createReadStream } from 'node:fs'
import { stat } from 'node:fs/promises'
import { createServer } from 'node:http'
import { extname, resolve, sep } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = fileURLToPath(new URL('audience/', import.meta.url))
const resolvedRoot = resolve(root)
const mime = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png', '.woff2': 'font/woff2',
}
const port = 4518
const origin = 'http://127.0.0.1:' + port
const server = createServer(async (req, res) => {
  try {
    if (req.method !== 'GET' && req.method !== 'HEAD') {
      res.writeHead(405, { Allow: 'GET, HEAD' }).end()
      return
    }
    const requested = decodeURIComponent(new URL(req.url, origin).pathname)
    const file = resolve(root, '.' + (requested === '/' ? '/index.html' : requested))
    if (!file.startsWith(resolvedRoot + sep)) {
      res.writeHead(403).end()
      return
    }
    const info = await stat(file)
    if (!info.isFile()) {
      res.writeHead(404).end()
      return
    }
    res.writeHead(200, {
      'Content-Type': mime[extname(file)] ?? 'application/octet-stream',
      'Content-Length': info.size,
    })
    if (req.method === 'HEAD') res.end()
    else createReadStream(file).on('error', () => res.destroy()).pipe(res)
  }
  catch {
    res.writeHead(404).end()
  }
})
server.on('error', error => {
  console.error(error.message)
  process.exitCode = 1
})
server.listen(port, '127.0.0.1', () => {
  console.log('Open ' + origin + '/#/1 in Chrome or Edge.')
  console.log('Start the model walkthrough: ' + origin + '/#/2  |  Stop with Ctrl+C.')
})
