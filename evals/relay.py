"""Line in: '<endpoint> <json>'. Line out: the server's JSON. One keep-alive HTTPS connection to Slumbot."""
import http.client, sys, time
c = None
for line in sys.stdin:
    path, body = line.rstrip("\n").split(" ", 1)
    for k in range(6):
        try:
            if c is None: c = http.client.HTTPSConnection("slumbot.com", timeout=40)
            c.request("POST", "/api/" + path, body, {"Content-Type": "application/json"})
            r = c.getresponse(); d = r.read().decode(); break
        except Exception as e:
            c = None; time.sleep(2 ** k)
            # an action may already have reached the server: never replay it, abandon the hand instead
            if path == "act": d = '{"error_msg": "connection lost"}'; break
            d = '{"error_msg": "%s"}' % type(e).__name__
    print(d.replace("\n", " "), flush=True)
