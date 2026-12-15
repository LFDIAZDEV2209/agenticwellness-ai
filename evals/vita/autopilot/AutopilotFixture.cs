using System.Text.Json;
using CoppAddresd.Application.Common;
using CoppAddresd.Application.Features.ProgramProgress.Commands.BulkAssignProgramContent;
using CoppAddresd.Application.Interfaces;
using CoppAddresd.Infrastructure.Repositories;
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
        var week = await db.ProgramWeeks.SingleAsync(w => w.EnrollmentId == seed.Enrollment && w.WeekNumber == 1);
        week.TasksSnapshot = WeekSnapshotJson.Serialize([
            new WeekSnapshotTaskRow(3, "emocional", 10, 1), new WeekSnapshotTaskRow(3, "podcast", 10, 2)
        ]);
        await db.SaveChangesAsync();
        await VitaAMetricAsync(db, "weight", "kg", "kg", "body_comp");
        var day = seed.Start.AddDays(2);
        var now = new DateTimeOffset(day.ToDateTime(new TimeOnly(15, 0), DateTimeKind.Utc));
        var clock = new CaptureClock { UtcNow = now };
        var module = new MedicationControlStore(db, Substitute.For<IPatientScopeGuard>(), clock);
        await module.CreateAsync(patient.Id, owner, "patient_reported",
            new(Guid.NewGuid(), null, "Producto QA", "supplement", 1, "unidad", "", "",
                ["08:00", "20:00"], "America/Bogota", day.AddDays(-1), null), default);
        await using var host = await VitaAHostAsync(captureEnabled: true, clock: clock,
            metrics: Substitute.For<IProgramMetricsQueue>(),
            configureServices: s => s.PostConfigure<AiServiceSettings>(v => v.InternalApiKey = key));
        using var client = VitaAClient(host, attachKey: false);
        var ready = Path.Combine(folder, "ready");
        await File.WriteAllTextAsync(ready+".tmp", JsonSerializer.Serialize(new {
            url = client.BaseAddress, owner, patient = patient.Id, database, now
        }));
        File.Move(ready+".tmp", ready);
        using var timeout = new CancellationTokenSource(TimeSpan.FromMinutes(90));
        while (!File.Exists(Path.Combine(folder, "stop")))
            await Task.Delay(300, timeout.Token);
    }
}
