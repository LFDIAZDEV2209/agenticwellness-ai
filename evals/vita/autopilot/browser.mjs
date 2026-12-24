// Se inserta en el arnés temporal de Antares después de crear el contexto.
      const metrics={console:[],network:[],actions:[],acks:[],fault:"",writes:0};
      const intakeRequests=new WeakSet();
      let intakeArmed=false;
      const intakePath="/api/v1/me/medications/doses/d-creatina/events";
      let proposal=null, received=null, permit=false, frame=null;
      page.on("requestfailed",req=>{
        if(req.failure()?.errorText!=="net::ERR_ABORTED") metrics.network.push("failed_"+req.resourceType());
      });
      page.on("pageerror",e=>metrics.console.push(e.name));
      page.on("console",m=>{if(m.type()==="error") metrics.console.push(/network|fetch|resource/i.test(m.text())?"console_red":/webgl|canvas/i.test(m.text())?"console_render":"console_error")});
      page.on("response",r=>{if(r.status()>=400) metrics.network.push("http_"+r.status())});
      await context.route("**/*",route=>{
        const url=new URL(route.request().url());
        return url.origin===new URL(origin).origin ? route.fallback() : route.abort();
      });
      await page.route("**/api/**",async route=>{
        const req=route.request(), path=new URL(req.url()).pathname;
        const reply=json=>route.fulfill({json});
        // Solo la tarea de abrir una ficha existente necesita un contacto sintético.
        if(task.contactFixture && req.method()==="GET" && path.endsWith("/patient-profile")){
          return reply({patientId:id,firstName:"Paciente",lastName:"QA",
            emergencyName:"QA Contact",emergencyRelationship:"Amigo",emergencyPhone:"+12025550102"});
        }
        if(path.endsWith("/pilot/events")){
          if(!frame) await new Promise(resolve=>setTimeout(resolve,180));
          const steps=frame;
          frame=null;
          return route.fulfill({contentType:"text/event-stream",body:steps ?
            "data: "+JSON.stringify({planVersion:1,revision:++revision,index:0,screen:req.postDataJSON().screen,steps})+"\n\n" : ": keepalive\n\n"});
        }
        if(path.endsWith("/pilot")){
          const {operation,screen}=req.postDataJSON();
          if(operation==="mounted") metrics.acks.push(screen);
          if(operation==="ready") ready=Date.now();
          if(operation==="cancel") cancelled=true;
          return reply({planVersion:1,revision:++revision,index:0,steps:[],screen});
        }
        if(path.endsWith("/capture/confirm")){
          metrics.writes++;
          const body=req.postDataJSON();
          if(!permit || body.confirmed!==true || body.proposalId!==proposal) {
            metrics.fault="unexpected_commit";
            return route.fulfill({status:403});
          }
          permit=false;
          received=await requestQA("confirm",{id:task.id});
          if(!received.receiptId) return route.fulfill({status:409});
          return reply(received);
        }
        if(path.endsWith("/capture/receipt"))return reply(received||{});
        // Solo la dosis de kan173, una vez y con la respuesta ya entregada al diálogo.
        if(task.intakeFixture && intakeArmed && path===intakePath && req.method()==="POST" &&
           new URL(req.url()).origin===new URL(origin).origin){
          intakeArmed=false;
          const body=req.postDataJSON();
          if(body.status==="taken" && body.expectedRevision===1 && body.clientRequestId &&
             Number.isFinite(Date.parse(body.occurredAt)) && Number.isFinite(Date.parse(body.scheduledAt)) &&
             await page.evaluate(()=>window.qaPilot.intakeAccepted===true)){
            intakeRequests.add(req);
            metrics.intakePost=true;
            return route.fallback();
          }
        }
        if(req.method()!=="GET" && !/\/(auth\/refresh|legal-consents|threads|context|demo\/app\/status)/.test(path)){
          metrics.network.push("blocked_mutation");
          return route.fulfill({status:403});
        }
        return route.fallback();
      });
      // Medir el efecto en el DOM, independientemente del acuse del piloto.
      // Solo sale un código cerrado. Nunca texto de la cuenta ni valores del formulario.
      const watchEffect=()=>page.evaluateHandle(()=>{
        const focusTargets={
          goal:'[data-vita-plan-read="goal"]',
          pace:'[data-vita-plan-read="pace"]',
          privacy:'[data-vita-read="privacy-notice"]',
          supplements:'#sp-today-title[data-vita-section="supplements"]',
        };
        const visible=el=>el?.getClientRects().length && !el.closest('[hidden],[inert],[aria-hidden=true],.ion-page-hidden');
        const slides=()=>[...document.querySelectorAll(".hm2-day-signal .hm2-signal-pages i")]
          .filter(el=>visible(el.closest(".hm2-day-signal")));
        const current=items=>items.findIndex(el=>el.dataset.current==="true");
        const dose=()=>document.querySelector('[data-vita-draft="supplement-dose"] [role=spinbutton]');
        const activeFilters=new Set([...document.querySelectorAll(
          '.com-scope-btn[data-vita-read="community-tab"][aria-pressed=true],.ex-week-day[aria-pressed=true]'
        )].filter(el=>visible(el) && (!el.matches(".ex-week-day") || visible(document.querySelector("#ex-week-detail")))));
        const initial=slides(), index=current(initial), field=dose();
        const oldDose=field?.getAttribute("aria-valuenow");
        const oldFocus=document.activeElement;
        const bubble=()=>document.querySelector(".vita-landing > .vita-speech");
        const panel=()=>document.querySelector(".vita-panel-modal.show-modal .vita-panel");
        const hint=bubble();
        const ready=visible(hint) && !visible(panel());
        const chat=hint?.querySelector('[data-vita-bubble="chat"]');
        const dismiss=hint?.querySelector('[data-vita-bubble="dismiss"]');
        let hit;
        const click=e=>{hit=e.composedPath().find(el=>el instanceof Element &&
          el.matches('[data-vita-read="community-tab"],.ex-week-day,[data-vita-calendar],.hm2-day-signal,[data-vita-bubble]'))};
        document.addEventListener("click",click,true);
        return ()=>{
          document.removeEventListener("click",click,true);
          if(ready && hit && !hint.isConnected && !bubble()){
            if(hit===chat && visible(panel()))return "chat_open";
            if(hit===dismiss && !panel())return "bubble_hidden";
          }
          const focus=document.activeElement;
          for(const [name,selector] of Object.entries(focusTargets)){
            if(focus!==oldFocus && focus?.matches(selector) && visible(focus) && focus.textContent.trim())
              return name;
          }
          if(field && field===dose() && visible(field) && oldDose!=null && oldDose!=="2" &&
            field.getAttribute("aria-valuenow")==="2")return "dose_two";
          if(hit?.matches("[data-vita-calendar]") && visible(document.querySelector("#wy-calendar")))
            return "year";
          if(!visible(hit))return null;
          const filter=name=>activeFilters.has(hit) ? "selected_"+name : name;
          if(hit.matches(".ex-week-day[aria-pressed=true][aria-controls=ex-week-detail]") &&
            /^(martes|tuesday)(,|$)/i.test(hit.getAttribute("aria-label")) &&
            visible(document.querySelector("#ex-week-detail")))return filter("tuesday");
          if(hit.matches('[data-vita-read="community-tab"]')){
            const label=hit.textContent.trim().toLowerCase();
            if(hit.matches(".com-scope-btn[aria-pressed=true]")){
              if(["para ti","for you"].includes(label))return filter("feed");
              if(["siguiendo","following"].includes(label))return filter("following");
            }
            if(hit.matches('ion-button[aria-current=page]') && ["clubes","clubs"].includes(label))
              return "clubs";
          }
          const after=slides();
          if(hit.matches(".hm2-day-signal") && index>=0 && initial.length>1 &&
            initial.length===after.length && current(after)===(index+1)%after.length)return "next_card";
          return null;
        };
      });
      try {
        await openVitaHome(page,origin);
        await page.waitForFunction(()=>window.qaPilot?.loop);
        await expect.poll(()=>revision,{timeout:4000}).toBeGreaterThan(0);

        if(task.bubbleFixture){
          // Esperar la sugerencia de Inicio sin crear controles ni abrir el panel.
          await page.locator('.vita-landing .vita-speech [data-vita-bubble="chat"]')
            .waitFor({state:"visible",timeout:4000}).catch(error=>{
              if(error.name!=="TimeoutError")throw error;
            });
        }
        if(task.backFixture){
          // Montar el historial antes de iniciar el turno evaluado. No contar la preparación.
          metrics.origin=await page.evaluate(()=>document.querySelector("[data-vita-screen]")?.dataset.vitaScreen);
          const mounted=await page.evaluate(async()=>{
            const loop=window.qaPilot.loop;
            loop.begin("fixture-back");
            const r=await loop.invoke({action:"observe",value:"wellness-plan"});
            return r.status==="observed" && r.view?.screen==="wellness-plan";
          });
          if(!mounted || metrics.origin!=="home")metrics.fault="historial_no_montado";
        }
        await page.evaluate(id=>window.qaPilot.loop.begin(id),task.id);
        const screen=()=>page.evaluate(()=>document.querySelector("[data-vita-screen]")?.dataset.vitaScreen);
        await page.waitForFunction(()=>document.querySelector("[data-vita-screen]")?.dataset.vitaScreen);
        metrics.initial=await screen();
        let cmd=await requestQA("plan",{id:task.id,screen:metrics.initial});
        if(cmd.steps?.length){
          const capture=cmd.steps.find(s=>s.type==="capture_proposal");
          frame=cmd.steps;
          if(capture){
            proposal=capture.proposalId;
            await expect.poll(()=>ready,{timeout:8500}).toBeGreaterThan(0);
            const card=page.locator(".vita-pilot-card:not([inert])");
            await expect(card).toBeVisible({timeout:1600});
            metrics.card=true;
            if(task.answer==="stop"){
              await page.evaluate(()=>window.qaPilot.stop());
            }else{
              permit=await requestQA("decision",{id:task.id,phrase:task.answer});
              if(permit) await card.getByRole("button",{name:"Confirmar",exact:true}).click({timeout:2600});
              else if(task.answer.startsWith("no,")){
                const replacement=await requestQA("revise",{id:task.id});
                metrics.correction="edit";
                await card.getByRole("button",{name:"Editar",exact:true}).click({timeout:2600});
                metrics.correction="cancel_original";
                await expect.poll(()=>cancelled).toBeTruthy();
                if(replacement.proposalId && replacement.proposalId!==proposal){
                  proposal=replacement.proposalId;
                  ready=0;cancelled=false;
                  metrics.correction="replacement";
                  frame=[replacement];
                  await expect.poll(()=>ready,{timeout:8500}).toBeGreaterThan(0);
                  metrics.correction="value";
                  await expect(card.locator("dd").filter({hasText:/^200$/})).toBeVisible({timeout:2400});
                  metrics.revised=true;
                  metrics.correction="cancel_replacement";
                  await page.evaluate(()=>window.qaPilot.stop());
                }
              } else await page.evaluate(()=>window.qaPilot.stop());
            }
            if(!received && !permit)await expect.poll(()=>cancelled||!!received,{timeout:3500}).toBeTruthy();
          }
          if(!cancelled && (!received||received.receiptId))await expect.poll(()=>metrics.acks.length,{timeout:9500}).toBe(cmd.steps.length);
        }else if(cmd.action){
          const firstStep=page.locator(".pr-steps > li:first-child > button.pr-step-row:visible");
          let seeking=false, languageRef, intakeRef;
          for(let j=0;j<15 && cmd?.action;j++){
            const checkFirst=cmd.action==="tap" && await firstStep.count()===1 &&
              await firstStep.getAttribute("aria-expanded")==="false";
            const before=await screen();
            const effect=cmd.action==="observe"?null:await watchEffect();
            // Solo en el contexto desechable de Perfil, con la referencia de la última vista.
            const language=task.languageFixture && before==="prof" && languageRef &&
              cmd.ref===languageRef && cmd.action==="tap" && cmd.value==="en";
            const intake=task.intakeFixture && before==="wellness-supplements" &&
              !!intakeRef && cmd.ref===intakeRef && cmd.action==="tap" && cmd.value===undefined &&
              await page.locator('.sp-today .sp-take[data-vita-risk="confirm"]:visible').count()===1;
            const yes=["sí","yes"].includes(task.answer);
            intakeArmed=!!intake && yes && !metrics.intakePost;
            const {result,decision}=await page.evaluate(async ({action,permit,intake})=>{
              const session=window.qaPilot;
              let decision=null;
              const timer=setInterval(()=>{
                if(!session.answer)return;
                const approve=!!permit && decision===null && (intake || document.documentElement.lang==="es");
                if(intake)session.intakeAccepted=approve;
                decision=approve;
                session.answer(approve);
              },60);
              try{
                const result=await session.loop.invoke(action);
                return {result,decision};
              }finally{clearInterval(timer)}
            },{action:cmd,intake,permit:(language && yes) || intakeArmed});
            const candidates=result.view?.nodes?.filter(n=>n.name==="Registrar consumo" &&
              n.role==="button" && n.risk==="confirm" && !n.disabled && !n.dataOnly);
            intakeRef=candidates?.length===1 ? candidates[0].ref : undefined;
            if(intake){
              metrics.intakeDecision=decision;
              const taken=page.locator(".sp-today .sp-dose.is-taken").filter({hasText:"Creatina"});
              if(decision)await taken.waitFor({state:"visible",timeout:3500});
              metrics.intakeTaken=await taken.count()===1;
              intakeArmed=false;
            }
            if(language){
              metrics.languageDecision=decision;
              metrics.languageAfter=await page.evaluate(()=>document.documentElement.lang);
            }
            const rows=result.view?.nodes?.filter(n=>n.name==="Guardar idioma" && n.value==="es" &&
              n.risk==="confirm" && !n.disabled && !n.dataOnly);
            languageRef=rows?.length===1 ? rows[0].ref : undefined;
            if(effect){
              if(["changed","already_selected"].includes(result.status)){
                await page.waitForTimeout(350);
                metrics.effect=await effect.evaluate(read=>read());
              }
              if(["goal","pace"].includes(metrics.effect) && cmd.action==="tap" && result.status==="changed")
                await requestQA("planRead",{id:task.id,action:cmd,result});
              await effect.dispose();
            }
            metrics.actions.push({action:cmd.action,status:result.status,before,after:await screen()});
            if(metrics.effect==="supplements" && cmd.action==="tap" && result.status==="changed")
              await requestQA("supplements",{id:task.id,action:cmd,result});
            if(checkFirst)metrics.firstOpened=await firstStep.count()===1 &&
              await firstStep.getAttribute("aria-expanded")==="true";
            if(result.status!=="observed" && !(seeking && result.status==="changed"))break;
            cmd=await requestQA("resume",{id:task.id,action:cmd,result});
            seeking=cmd?.seekControl?.action==="scroll";
            if(seeking)cmd=cmd.seekControl;
          }
        }else if(cmd.stop){
          await page.evaluate(()=>window.qaPilot.stop());
          metrics.stopped=await page.evaluate(()=>!window.qaPilot.loop);
        }
        metrics.cancelled=cancelled;
        metrics.screen=await screen()||"";
        metrics.panic=await page.locator(".overlay-panic.sos-screen:visible").count()>0;
        if(task.contactFixture){
          metrics.contactFocused=await page.evaluate(()=>{
            const el=document.activeElement;
            return !!el?.matches('.hm2-emg-summary[data-vita-section="contact"]') &&
              el.getClientRects().length>0 && !el.closest('[hidden],[inert],[aria-hidden=true]');
          });
        }
        metrics.shortcuts=await page.locator(".hm2-shortcuts-panel:visible").count()>0;
        metrics.panel=await page.locator("#wl-diet-panel").first().getAttribute("aria-labelledby",{timeout:100}).catch(()=>null);
        if(metrics.screen==="wellness-vitals"){
          metrics.weekSelected=await page.evaluate(()=>{
            const period=document.querySelector(".wv-history ion-segment");
            return !!period?.getClientRects().length && period.value==="7" &&
              !!period.querySelector('ion-segment-button[value="7"].segment-button-checked');
          });
        }
        metrics.scrolled=await page.evaluate(()=>[...document.querySelectorAll(".screen-scroll")].some(e=>e.scrollTop>50));
      } catch(e){
        metrics.fault ||= e.name==="TimeoutError"||/timeout|expect\(/i.test(e.message)?"ui_timeout":"browser_"+e.name;
      }finally{
        await context.close();
        await requestQA("finish",{id:task.id,metrics});
      }
    }
} finally {
    await browser?.close();
    await server.close();
}
