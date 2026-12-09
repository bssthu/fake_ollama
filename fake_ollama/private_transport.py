"""Send private HTTP traffic only over a socket accepted by the owned model process."""

import asyncio
import os

import httpx
import psutil


class UnownedModelConnection(httpx.ConnectError):
    pass


def _owns_connection(process, server, client):
    if process is None or process.returncode is not None:
        return False
    try:
        owner = psutil.Process(process.pid)
        # Windows also keeps children of the executable in its non-breakaway
        # Job. POSIX retains the guardian as the group's parent until stop.
        if os.name != 'nt' and process.guardian.returncode is not None:
            return False
        candidates = [owner, *owner.children(recursive=True)]
        for candidate in candidates:
            if os.name != 'nt' and (candidate == owner or os.getpgid(candidate.pid) != process.pid):
                continue
            if any(conn.laddr == server and conn.raddr == client
                   and conn.status == psutil.CONN_ESTABLISHED
                   for conn in candidate.net_connections(kind='tcp')):
                return process.returncode is None
    except (psutil.Error, OSError):
        pass
    return False


class PrivateModelTransport(httpx.AsyncHTTPTransport):
    def __init__(self, get_process):
        # Verify each connection independently, including requests that waited in a queue.
        super().__init__(trust_env=False, limits=httpx.Limits(max_keepalive_connections=0))
        self.get_process = get_process

    async def handle_async_request(self, request):
        if request.url.host not in ('127.0.0.1', 'localhost', '::1'):
            raise UnownedModelConnection('隐私模式仅允许本机模型连接')
        verified = False

        async def trace(event, info):
            nonlocal verified
            if event == 'connection.connect_tcp.complete':
                stream = info['return_value']
                try:
                    server = stream.get_extra_info('server_addr')
                    client = stream.get_extra_info('client_addr')
                    process = self.get_process()
                    if server and client and process is not None and process.returncode is None:
                        # The TCP handshake may complete just before accept().
                        for delay in (0, .01, .03, .06, .1):
                            if delay:
                                await asyncio.sleep(delay)
                            if await asyncio.to_thread(_owns_connection, process, server[:2], client[:2]):
                                verified = True
                                return
                    raise UnownedModelConnection('隐私模式无法确认连接属于本服务启动的模型进程')
                except BaseException:
                    await stream.aclose()
                    raise
            if event == 'http11.send_request_headers.started' and not verified:
                raise UnownedModelConnection('隐私模式无法验证模型连接')

        request.extensions['trace'] = trace
        return await super().handle_async_request(request)
