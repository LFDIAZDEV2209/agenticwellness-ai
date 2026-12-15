"""Reutiliza el montaje de PilotHost versionado por Antares. No cambia src/."""

from .stack import APP, HERE


def script():
    source = (APP / "e2e/vita-pilot.mjs").read_text("utf8")
    setup = source[: source.index("  for (const [width")]
    setup = setup.replace(
        'const id = "11111111-1111-4111-8111-111111111111";', "const id=process.env.QA_OWNER;"
    )
    setup = setup.replace('"node_modules/.tmp/pilot-e2e"', '"test-results/"+process.env.QA_RUN')
    middle = source[
        source.index("    const context = await browser.newContext") : source.index(
            '      if (path.endsWith("/pilot/events"))'
        )
    ]
    tail = source[
        source.index('      if (path.includes("/threads/') : source.index(
            "    try {\n      await openVitaHome"
        )
    ]
    return (
        setup
        + """
    async function requestQA(operation,data) {
      const res=await fetch(process.env.QA_LOCAL+"/"+operation,{
        method:"POST",headers:{"Content-Type":"application/json","X-QA":process.env.QA_KEY},
        body:JSON.stringify(data),signal:AbortSignal.timeout(300000)});
      if(!res.ok)throw Error("QA_"+res.status);
      return await res.json();
    }
    const width=390,height=844,mode="autopilot";
    for(const task of await requestQA("tasks",{})){
    """
        + middle
        # El 204 genérico ocultaría la única petición autorizada a la simulación de kan173.
        + "      if(intakeRequests.has(request)) return route.fallback();\n"
        + tail
        + (HERE / "browser.mjs").read_text("utf8")
    )
