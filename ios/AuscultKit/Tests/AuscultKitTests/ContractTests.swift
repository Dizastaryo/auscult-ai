import Foundation
import XCTest
@testable import AuscultKit

/// The fixtures are real answers of server/heartapi (server/tools/contract_fixtures.py). If the server changes its contract, these fail.
func fixture(_ name: String) throws -> Data {
    let url = try XCTUnwrap(Bundle.module.url(forResource: name, withExtension: "json", subdirectory: "Fixtures"))
    return try Data(contentsOf: url)
}

func decode<T: Decodable>(_ type: T.Type, _ name: String) throws -> T {
    try JSONCoding.decoder.decode(T.self, from: fixture(name))
}

/// Answers requests from a queue of (status, fixture or body).
final class QueueTransport: Transport, @unchecked Sendable {
    var replies: [(Int, Data)]
    var seen: [HTTPRequest] = []
    init(_ replies: [(Int, Data)]) { self.replies = replies }
    func send(_ request: HTTPRequest) async throws -> HTTPResponse {
        seen.append(request)
        guard !replies.isEmpty else { throw URLError(.notConnectedToInternet) }
        let (status, body) = replies.removeFirst()
        return HTTPResponse(status: status, body: body)
    }
}

final class ContractTests: XCTestCase {
    func testLoginAnswers() throws {
        let s = try decode(LoginStarted.self, "login_started")
        XCTAssertEqual(s.code.count, 6)
        XCTAssertTrue(s.link.hasPrefix("https://wa.me/77000000001?text="))
        XCTAssertEqual(try decode(LoginPolled.self, "login_pending").status, "pending")
        let v = try decode(LoginPolled.self, "login_verified")
        XCTAssertEqual(v.user?.phone, "+77011232145")
        XCTAssertNotNil(v.token)
    }

    func testAccountAndFamily() throws {
        let me = try decode(Me.self, "me")
        XCTAssertEqual(me.user.name, "Айгерим")
        XCTAssertEqual(me.people.map(\.name), ["Айгерим", "Алия"])
        let alia = me.people[1]
        XCTAssertEqual(alia.branch, .child)
        XCTAssertEqual(alia.model, "детская")
        XCTAssertTrue((1...12).contains(try XCTUnwrap(alia.birthMonth)))       // the fixtures' ages are kept, so the month moves
        XCTAssertEqual(me.people[0].reliability, "limited")         // 34: the adults' model is reliable from 40
    }

    func testEveryMessageKindDecodes() throws {
        let new = try decode(ChatDetail.self, "chat_new")
        XCTAssertEqual(new.messages.first?.kind, .text)
        XCTAssertTrue(new.messages.first?.text?.contains("ИИ-помощник") ?? false)

        let choices = try decode(NewMessages.self, "say_choices").messages
        XCTAssertEqual(choices.map(\.kind), [.text, .text, .choices])
        XCTAssertEqual(choices.last?.choices, Choices(options: ["Быстро устаёт", "Ничего из этого"], multiple: true))

        let request = try XCTUnwrap(try decode(NewMessages.self, "say_request").messages.compactMap(\.recordRequest).first)
        XCTAssertEqual(request.person, "Алия")
        XCTAssertEqual(request.branch, .child)
        XCTAssertEqual(request.sites, Site.allCases)
        XCTAssertEqual(request.seconds.best, 20)

        let rec = try decode(NewMessages.self, "recordings").messages
        XCTAssertEqual(rec.map(\.kind), [.recordings, .analysis, .text, .plan])
        XCTAssertEqual(rec[0].recordings?.files.map(\.site), [.PV, .MV])
        let card = try XCTUnwrap(rec[1].card)
        XCTAssertEqual(card.person, "Алия")
        XCTAssertEqual(card.branch, .child)
        XCTAssertEqual(card.symptoms, ["fatigue"])
        XCTAssertEqual(card.child?.threshold, 0.45)
        XCTAssertNotNil(card.child?.score)

        let urgent = try decode(NewMessages.self, "say_urgent").messages
        XCTAssertEqual(urgent.compactMap(\.urgent).first?.reasons, ["chest_pain"])
    }

    /// The paperclip, as the server answers it: each file checked at once, "Чьи это записи?" with the family as buttons, and on a name
    /// the verdict first, with `explain` asking for the assistant's words.
    func testPaperclipFlowDecodes() throws {
        let files = try decode(NewMessages.self, "files_whose")
        XCTAssertNil(files.explain)
        XCTAssertEqual(files.messages.map(\.kind), [.files, .text, .choices])
        let sent = try XCTUnwrap(files.messages[0].sentFiles).files
        XCTAssertEqual(sent.map(\.point), [nil, .MV, nil])
        XCTAssertEqual(sent.map { $0.problem == nil }, [true, true, false])
        XCTAssertEqual(sent.first?.compressed, false)
        XCTAssertEqual(files.messages[1].text, "Чьи это записи?")
        let whose = try XCTUnwrap(files.messages[2].choices)
        XCTAssertEqual(whose.options, ["Айгерим, 34 года", "Алия, 6 лет", "Другой человек"])
        XCTAssertEqual(whose.whose?["Другой человек"], "other")
        XCTAssertNotNil(whose.whose?["Алия, 6 лет"])

        let verdict = try decode(NewMessages.self, "say_whose")
        XCTAssertEqual(verdict.explain, true)
        XCTAssertEqual(verdict.messages.map(\.kind), [.text, .analysis])
        XCTAssertEqual(verdict.messages[1].card?.person, "Айгерим")
    }

    func testHistoryAndResults() throws {
        let chats = try decode([ChatSummary].self, "chats")
        XCTAssertEqual(chats.count, 1)
        XCTAssertNotNil(chats[0].verdict)
        XCTAssertNil(chats[0].pending)
        let chat = try decode(ChatDetail.self, "chat")
        XCTAssertTrue(chat.messages.contains { $0.kind == .analysis })

        let child = try decode(ResultDetail.self, "result_child")
        XCTAssertEqual(child.analysis.branch, .child)
        XCTAssertEqual(child.envelopes.count, 2)
        XCTAssertEqual(child.envelopes[0].count, 400)
        XCTAssertEqual(child.analysis.recordings[0].attention.count, 100)
        XCTAssertEqual(child.card.symptoms, ["fatigue"])

        let adult = try decode(ResultDetail.self, "result_adult")
        XCTAssertEqual(adult.analysis.branch, .adult)
        XCTAssertEqual(adult.card.adult?.rhythm, "regular")
        XCTAssertNotNil(adult.analysis.adult?.pulse.bpm)
        XCTAssertEqual(try decode([ResultCard].self, "results").count, 3)       // the card, the paperclip, the adult check
    }

    func testServerErrorBecomesAReadableMessage() async throws {
        let t = QueueTransport([(422, try fixture("error_bad_audio"))])
        let api = API(transport: t, tokens: MemoryTokenStore("tok"))
        do {
            _ = try await api.upload([Attachment(site: .AV, fileName: "x.wav", data: Data())], in: "c1")
            XCTFail("must throw")
        } catch let e as APIError {
            XCTAssertEqual(e.code, "unreadable_audio")
            XCTAssertTrue(e.message.contains("WAV"))
        }
        XCTAssertEqual(t.seen[0].headers["Authorization"], "Bearer tok")
        XCTAssertTrue(t.seen[0].headers["Content-Type"]?.hasPrefix("multipart/form-data; boundary=") ?? false)
    }

    func testNoConnection() async {
        let api = API(transport: QueueTransport([]), tokens: MemoryTokenStore())
        do {
            _ = try await api.me()
            XCTFail("must throw")
        } catch {
            XCTAssertEqual(error as? APIError, .offline)
        }
    }

    func testServerDates() {
        XCTAssertNotNil(ServerDate.parse("2026-12-05T16:30:35.745338+00:00"))
        XCTAssertNotNil(ServerDate.parse("2026-12-05T16:30:35Z"))
        XCTAssertNotNil(ServerDate.parse("2026-12-05T16:30:35.745338"))
        XCTAssertEqual(ServerDate.parse("2026-12-05T16:30:35.745Z")!.timeIntervalSince1970, ServerDate.parse("2026-12-05T16:30:35.745338+00:00")!.timeIntervalSince1970,
                       accuracy: 0.001)
    }
}

final class PlanContractTests: XCTestCase {
    func testPlanAfterTheResult() throws {
        let rec = try JSONCoding.decoder.decode(NewMessages.self, from: try fixture("recordings"))
        XCTAssertEqual(rec.messages.map(\.kind), [.recordings, .analysis, .text, .plan])
        let plan = try XCTUnwrap(rec.messages.last?.plan)
        XCTAssertEqual(plan.urgency, "weeks")
        XCTAssertEqual(plan.specialist, "pediatric_cardiologist")
        XCTAssertEqual(plan.tests.map(\.code), ["echo", "ecg"])        // ECG added by the server's safety rules
        XCTAssertFalse(plan.tests[1].why.isEmpty)
        let detail = try JSONCoding.decoder.decode(ResultDetail.self, from: try fixture("result_child"))
        XCTAssertEqual(detail.plan, plan)
        let beat = try XCTUnwrap(detail.analysis.shownCycle, "the server's picture of one heartbeat")
        XCTAssertEqual(beat.curve.count, 120)
        XCTAssertEqual(beat.murmur.count, 120)
        XCTAssertTrue(0 < beat.s1End && beat.s1End < beat.s2Start && beat.s2Start < beat.s2End && beat.s2End < 1)
        XCTAssertGreaterThanOrEqual(beat.beats, 5)
        XCTAssertEqual(detail.anamnesis?.riskFactors, ["prematurity"])
        let report = Report.make(detail, person: nil)
        XCTAssertTrue(report.patient.contains { $0.label == "Факторы риска" && $0.value == "недоношенность" })
        XCTAssertEqual(report.plan.first?.value, "В течение 2–4 недель")
        XCTAssertTrue(report.plan.contains { $0.label == "УЗИ сердца (ЭхоКГ)" })
        let adult = try JSONCoding.decoder.decode(ResultDetail.self, from: try fixture("result_adult"))
        XCTAssertNil(adult.plan)
        XCTAssertTrue(Report.make(adult, person: nil).plan.isEmpty)
    }

    func testPlanWords() {
        XCTAssertEqual(Texts.specialist("pediatric_cardiologist"), "Детский кардиолог")
        XCTAssertEqual(Texts.urgencyTone("now"), .urgent)
        XCTAssertEqual(Texts.test("holter"), "Холтер: ЭКГ за сутки")
        XCTAssertEqual(Texts.riskList(["smoking", "diabetes"]), "курение, диабет")
        XCTAssertEqual(Texts.symptomList(["chest_pain_on_exertion"]), "боль в груди при нагрузке")
    }
}
