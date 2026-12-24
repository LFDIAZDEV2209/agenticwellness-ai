using System.Text.Json;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Http;
using CoppAddresd.Application.Common;
using CoppAddresd.Application.Features.FoodAi;
using CoppAddresd.Application.Features.ProgramProgress.Commands.BulkAssignProgramContent;
using CoppAddresd.Application.Interfaces;
using CoppAddresd.Infrastructure.Repositories;
using CoppAddresd.Infrastructure.Services;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;
using NSubstitute;

namespace CoppAddresd.IntegrationTests;

public sealed partial class NutritionPlanWorkflowTests
{
    [NutritionPostgresFact]
    public async Task AutopilotLocalOnly()
    {
        var folder = Environment.GetEnvironmentVariable("VITA_QA_DIR");
        if (folder is null) return;
        var key = Environment.GetEnvironmentVariable("VITA_QA_KEY")!;
        Assert.True(key.Length >= 32);
        var cs = new Npgsql.NpgsqlConnectionStringBuilder(server);
        Assert.Equal("127.0.0.1", cs.Host);
        Assert.Equal("vita_qa_test", cs.Database);
        await using var db = Context();
        var seed = await EffectiveSeedAsync(db);
        var patient = await db.PatientProfiles.SingleAsync(p => p.Id == seed.Patient);
        var owner = patient.UserId!.Value;
        var pending = await BatteryAsync(db, patient.Id, completed: false);
        var week = await db.ProgramWeeks.SingleAsync(w => w.EnrollmentId == seed.Enrollment && w.WeekNumber == 1);
        week.TasksSnapshot = WeekSnapshotJson.Serialize([
            new WeekSnapshotTaskRow(3, "emocional", 10, 1), new WeekSnapshotTaskRow(3, "podcast", 10, 2)
        ]);
        db.HabitTemplates.Add(new() { Id = Guid.NewGuid(), Code = "agua", Name = "Agua", Category = "hidratacion" });
        foreach (var meal in new[] { "des", "alm", "mer", "cen" })
            if (!await db.HabitTemplates.AnyAsync(h => h.Code == meal))
                db.HabitTemplates.Add(new() { Id = Guid.NewGuid(), Code = meal, Name = meal, Category = "nutricion" });
        await db.SaveChangesAsync();
        await VitaAMetricAsync(db, "weight", "kg", "kg", "body_comp");
        var day = seed.Start.AddDays(2);
        // 08:10 de Bogotá. La toma de las 08:00 sigue dentro de MedicationSnooze.Window.
        var now = new DateTimeOffset(day.ToDateTime(new TimeOnly(13, 10), DateTimeKind.Utc));
        var clock = new CaptureClock { UtcNow = now };
        var module = new MedicationControlStore(db, Substitute.For<IPatientScopeGuard>(), clock);
        await module.CreateAsync(patient.Id, owner, "patient_reported",
            new(Guid.NewGuid(), null, "Producto QA", "supplement", 1, "unidad", "", "",
                ["08:00", "20:00"], "America/Bogota", day.AddDays(-1), null), default);
        await using var host = await VitaAHostAsync(captureEnabled: true, clock: clock,
            metrics: Substitute.For<IProgramMetricsQueue>(),
            configureServices: services =>
            {
                AddNextStepRepositories(services);
                // El host aislado usa dobles vacíos: sin esto ninguna comida puede proponerse.
                services.AddScoped<INutritionProvider, DatabaseNutritionProvider>();
                services.AddScoped<INutritionCalculator, NutritionCalculator>();
                services.AddSingleton<IStartupFilter>(new AutopilotLog());
                services.PostConfigure<AiServiceSettings>(v => v.InternalApiKey = key);
            });
        // Solo el paciente sintético del servidor local puede posponer un aviso.
        host.Configuration["Medications:DemoReminderUserIds"] = owner.ToString("D");
        host.Configuration["Medications:DemoRemindersOnly"] = "true";
        using var client = VitaAClient(host, attachKey: false);
        var ready = Path.Combine(folder, "ready");
        await File.WriteAllTextAsync(ready+".tmp", JsonSerializer.Serialize(new {
            url = client.BaseAddress, owner, patient = patient.Id, database, now, assessment = pending.Id
        }));
        File.Move(ready+".tmp", ready);
        using var timeout = new CancellationTokenSource(TimeSpan.FromMinutes(90));
        while (!File.Exists(Path.Combine(folder, "stop")))
            await Task.Delay(300, timeout.Token);
    }

    // Registrar solo el código HTTP y duración del servidor, sin parámetros ni cabeceras de entrada.
    private sealed class AutopilotLog : IStartupFilter
    {
        public Action<IApplicationBuilder> Configure(Action<IApplicationBuilder> next) => app =>
        {
            app.Use(async (HttpContext context, RequestDelegate call) =>
            {
                var timer = System.Diagnostics.Stopwatch.StartNew();
                context.Response.OnStarting(() =>
                {
                    context.Response.Headers["X-QA-Log"] = $"{context.Response.StatusCode}:{timer.ElapsedMilliseconds}";
                    return Task.CompletedTask;
                });
                await call(context);
            });
            next(app);
        };
    }
}
